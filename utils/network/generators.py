"""
generators.py

This module provides classes for generating and manipulating lattice structures
and graphs. It includes functionality for creating regular and perturbed lattices,
as well as constructing different types of graphs from point sets in either 2D or 3D.
"""

import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree, Voronoi
from ..helpers.common import UnionFind
from collections import defaultdict
from itertools import product


class LatticeGenerator:
    """
    A class for generating and manipulating lattice structures in 2D or 3D space.

    This class provides methods to create regular lattices and apply various types
    of perturbations to them, including uniform, Pareto, and Cauchy distributions.

    Attributes:
        size (int): Number of points along each dimension
        dimensions (int): Number of spatial dimensions (2 or 3)
        C (float): Scaling factor for the lattice spacing
        points (numpy.ndarray): Generated lattice points
        box_size (numpy.ndarray): Size of the containing box (array of length d)
    """

    def __init__(self, size, dimensions=2, C=1):
        """
        Initialize the LatticeGenerator.

        Args:
            size (int): Number of points along each dimension
            dimensions (int, optional): Number of spatial dimensions. Defaults to 2.
            C (float, optional): Scaling factor for lattice spacing. Defaults to 1.

        Raises:
            ValueError: If dimensions is not 2 or 3
        """
        if dimensions not in [2, 3]:
            raise ValueError("Dimensions must be either 2 or 3")
        self.size = size
        self.dimensions = dimensions
        self.C = C
        self.points = None
        self.box_size = np.array([size * C] * dimensions)  # e.g. [L, L] or [L, L, L]

    @property
    def num_points(self):
        return self.size ** self.dimensions

    def generate_random(self):
        """
        Randomly place the predetermined number of points within the box.
        Points are uniformly distributed throughout the box volume (2D or 3D).

        Returns:
            numpy.ndarray
                Array of randomly distributed points of shape (num_points, d)
        """
        self.points = np.random.uniform(
            low=0,
            high=self.box_size,
            size=(self.num_points, self.dimensions)
        )
        return self.points

    def generate_lattice(self):
        """
        Generate a regular lattice structure in 2D or 3D.

        Returns:
            numpy.ndarray: Array of lattice points with shape (N^d, d)
                           where N is the size and d is the number of dimensions
        """
        coords = [np.arange(self.size) * self.C for _ in range(self.dimensions)]
        meshgrid = np.meshgrid(*coords, indexing='ij')  # ensure each dimension is separate
        self.points = np.column_stack([grid.ravel() for grid in meshgrid]) + 0.5 * self.C
        return self.points

    def perturb_lattice(self, alpha):
        """
        Apply uniform random perturbations to the lattice points (periodic).

        Args:
            alpha (float): Relative magnitude of the perturbation

        Returns:
            numpy.ndarray: Perturbed lattice points

        Raises:
            ValueError: If lattice hasn't been generated yet
        """
        if self.points is None:
            raise ValueError("Lattice has not been generated yet. Call generate_lattice() first.")

        if alpha != 0:
            displacements = np.random.uniform(-alpha/2, alpha/2, self.points.shape) * self.C
            self.points += displacements
            # Apply periodic boundary conditions
            self.points %= self.box_size
        return self.points

    def perturb_lattice_cauchy(self, alpha=1, max_displacement=None):
        """
        Perturb the lattice using a Cauchy distribution for heavy-tailed displacements (periodic).

        Args:
            alpha (float, optional): Scale parameter for the Cauchy distribution. Defaults to 1.
            max_displacement (float, optional): Maximum allowed displacement magnitude.

        Returns:
            numpy.ndarray: Perturbed lattice points

        Raises:
            ValueError: If lattice hasn't been generated or if alpha <= 0
        """
        if self.points is None:
            raise ValueError("Lattice has not been generated yet. Call generate_lattice() first.")

        if alpha <= 0:
            raise ValueError("alpha must be greater than 0.")

        scale = alpha * self.C / 2
        displacements = scale * np.random.standard_cauchy(size=self.points.shape)

        if max_displacement is not None:
            displacements = np.clip(displacements, -max_displacement, max_displacement)

        self.points += displacements
        self.points %= self.box_size
        return self.points

    def perturb_lattice_pareto(self, alpha=1, delta=1.5, max_displacement=None):
        """
        Perturb the lattice using a symmetric Pareto distribution for power-law displacements (periodic).

        Args:
            alpha (float, optional): Scale factor for perturbations. Defaults to 1.
            delta (float, optional): Shape parameter of Pareto distribution. Defaults to 1.5.
            max_displacement (float, optional): Maximum allowed displacement magnitude.

        Returns:
            numpy.ndarray: Perturbed lattice points

        Raises:
            ValueError: If lattice hasn't been generated or if delta <= 0
        """
        if self.points is None:
            raise ValueError("Lattice has not been generated yet. Call generate_lattice() first.")

        if delta <= 0:
            raise ValueError("delta must be greater than 0.")

        x_min = alpha * self.C / 2
        num_points = self.points.shape[0]
        dims = self.points.shape[1]

        u = np.random.uniform(0, 1, size=(num_points, dims))
        displacements = x_min / (u ** (1 / delta))
        signs = np.random.choice([-1, 1], size=(num_points, dims))
        displacements *= signs

        if max_displacement is not None:
            displacements = np.clip(displacements, -max_displacement, max_displacement)

        self.points += displacements
        self.points %= self.box_size
        return self.points

    def generate_rsa(self, radius, max_attempts=None):
        """
        Generate a Random Sequential Adsorption (RSA) packing in the periodic box.

        Particles (disks in 2D, spheres in 3D) of the given radius are placed
        one at a time at uniformly random positions, rejecting any placement that
        overlaps with an existing particle. The process continues until
        max_attempts consecutive rejections occur.

        The packing fraction phi = N_placed * v_particle / V_box, where
        v_particle is the area/volume of one particle. In 2D the saturation
        limit for monodisperse disks is phi_sat ~ 0.547.

        RSA packings are nonhyperuniform but possess short-range local order
        due to the non-overlap constraint.

        Args:
            radius (float): Particle radius.
            max_attempts (int, optional): Maximum consecutive failed attempts
                before stopping. Defaults to 10 * num_points.

        Returns:
            numpy.ndarray: Array of particle centers with shape (N_placed, d).
        """
        if max_attempts is None:
            max_attempts = 10 * self.num_points

        L = self.box_size
        d = self.dimensions
        diameter = 2.0 * radius
        placed = []

        consecutive_failures = 0
        while len(placed) < self.num_points and consecutive_failures < max_attempts:
            candidate = np.random.uniform(0, L[0], size=d)

            if len(placed) == 0:
                placed.append(candidate)
                consecutive_failures = 0
                continue

            # Check overlap with all existing particles using minimum-image convention
            existing = np.array(placed)
            diff = existing - candidate
            # Periodic wrapping
            for dim in range(d):
                diff[:, dim] -= L[dim] * np.round(diff[:, dim] / L[dim])
            dists = np.linalg.norm(diff, axis=1)

            if np.all(dists >= diameter):
                placed.append(candidate)
                consecutive_failures = 0
            else:
                consecutive_failures += 1

        self.points = np.array(placed)
        return self.points

    def get_points(self):
        """
        Get the current lattice points.

        Returns:
            numpy.ndarray: Current lattice points
        """
        return self.points


class GraphGenerator:
    """
    A class that, given a set of points (2D or 3D) and box dimensions,
    can generate various types of periodic or strict (clipped) networks,
    including Delaunay, Gabriel, Voronoi-based, etc.
    """

    def __init__(self, points, box_dimensions):
        """
        Initialize with points and box dimensions.

        Parameters
        ----------
        points : (N, D) numpy array
            Point set in D=2 or D=3 dimensions.
        box_dimensions : array-like
            Size of box in each dimension [Lx, Ly] or [Lx, Ly, Lz].
        """
        if points.shape[1] not in [2, 3]:
            raise ValueError("Input points must be 2D or 3D.")

        self.points = points
        self.dim = points.shape[1]
        self.box_dimensions = np.array(box_dimensions)

        # Create initial spatial data structures
        self._update_spatial_structures(points)

        # Set bounding box from origin to box_dimensions
        self._bounding_min = np.zeros(self.dim)
        self._bounding_max = self.box_dimensions

        # For convenience, define min_x, max_x, etc. in 2D or 3D
        if self.dim == 2:
            self.min_x, self.max_x = 0, self.box_dimensions[0]
            self.min_y, self.max_y = 0, self.box_dimensions[1]
        else:
            self.min_x, self.max_x = 0, self.box_dimensions[0]
            self.min_y, self.max_y = 0, self.box_dimensions[1]
            self.min_z, self.max_z = 0, self.box_dimensions[2]

    def _update_spatial_structures(self, points):
        """
        Update the spatial data structures (KD-tree and Delaunay triangulation)
        for a given point set.

        Parameters
        ----------
        points : (N, D) numpy array
            The point set to build structures for
        """
        self.tree = cKDTree(points)
        self.tri = Delaunay(points)

    def compute_edge_distances(self, nodes, edges):
        """
        Compute distances between connected nodes, using minimum-image convention
        to account for periodic boundaries in each dimension.

        Args:
            nodes (np.ndarray): shape (N, d) containing node coordinates (d=2 or d=3)
            edges (np.ndarray): shape (M, 2) containing node indices that form edges

        Returns:
            distances (np.ndarray): shape (M,) containing edge distances
        """
        # We assume the box is rectangular or a rectangular prism,
        # so we handle each dimension with its own size.
        box_size = self.box_dimensions  # e.g. [Lx, Ly] or [Lx, Ly, Lz]

        pos1 = nodes[edges[:, 0]]
        pos2 = nodes[edges[:, 1]]
        disp = pos2 - pos1

        # Apply minimum image convention per dimension
        for dim_i in range(self.dim):
            L = box_size[dim_i]
            disp[:, dim_i] -= L * np.round(disp[:, dim_i] / L)

        distances = np.linalg.norm(disp, axis=1)
        return distances

    def create_periodic_replicas(self, points, buffer_distance=3.0):
        """
        Create periodic replicas of 'points' for a box of size self.box_dimensions.
        Works in 2D or 3D. In 2D, we replicate across x,y; in 3D, across x,y,z.

        Args:
            points (np.ndarray): NxD array of coordinates
            buffer_distance (float): Distance from border to include in replicas

        Returns:
            replicated_points (np.ndarray): Original points plus relevant periodic replicas
        """
        # For dimension d, produce all offsets in [-1, 0, 1]^d, skipping the (0,...,0).
        dims = self.dim
        box_size = self.box_dimensions

        replicas = [points]  # start with the original set

        # Build all neighbor offsets
        for offset in product([-1, 0, 1], repeat=dims):
            # skip the offset = (0,0,...) because that's the original box
            if all(o == 0 for o in offset):
                continue

            shift_vec = np.array(offset) * box_size
            shifted_points = points + shift_vec

            # Filter points that lie within the extended region
            # i.e. each coordinate must be in [-buffer_distance, L + buffer_distance]
            in_bounds_mask = np.ones(len(shifted_points), dtype=bool)
            for d in range(dims):
                coord = shifted_points[:, d]
                Ld = box_size[d]
                in_bounds_mask &= (coord >= -buffer_distance) & (coord <= Ld + buffer_distance)

            replicas.append(shifted_points[in_bounds_mask])

        return np.vstack(replicas)

    def wrap_periodic(self, positions):
        """
        Wrap points in a periodic bounding box of size self.box_dimensions.
        Works for 2D or 3D by applying modulo to each dimension.

        Parameters:
            positions (np.ndarray): NxD array of positions

        Returns:
            wrapped_positions (np.ndarray): NxD array of wrapped positions
        """
        positions = np.asarray(positions)
        if positions.shape[1] != self.dim:
            raise ValueError(f"positions must be Nx{self.dim} array")

        # Use modulo operation for wrapping each dimension individually
        wrapped_positions = positions.copy()
        for d in range(self.dim):
            wrapped_positions[:, d] %= self.box_dimensions[d]

        return wrapped_positions



    def merge_nearby_nodes(self, P, E, epsilon=1.0e-5):
        """
        Merge nodes in position array P whose distances are within 'epsilon'.
        Preserves periodic boundary conditions (approx) by wrapping first.

        Parameters:
            P (np.ndarray): shape (M, D), positions
            E (np.ndarray): shape (N, 2) or (N, 3), edge list (and optionally lengths)
            epsilon (float): Distance threshold for merging

        Returns:
            (P_merged, E_merged):
                P_merged: (M', D) updated position array
                E_merged: (N', 2 or 3) updated edge list after merging
        """
        # If there's no node or a single node, nothing to do
        num_nodes = P.shape[0]
        if num_nodes < 2:
            return P, E

        uf = UnionFind(num_nodes)

        # Use a KDTree on the *minimum-image* representative of each point inside
        # the periodic box, then expand the search slightly to catch cross-boundary
        # near-duplicates. This replaces the previous O(M^2) Python double-loop
        # with an O(M log M) spatial query.
        from scipy.spatial import cKDTree

        L = np.array(self.box_dimensions, dtype=float)
        wrapped = P - L * np.floor(P / L)

        # epsilon is tiny (default 1e-5), so we only need the immediate periodic
        # neighbours. Build the tree on the wrapped positions and query each
        # point against the wrapped tree, with periodic boxsize for cKDTree.
        tree = cKDTree(wrapped, boxsize=L)
        pairs = tree.query_pairs(epsilon, output_type="ndarray")
        for i, j in pairs:
            uf.union(int(i), int(j))

        representatives = np.array([uf.find(i) for i in range(num_nodes)])
        unique_reps = np.unique(representatives)

        # Map each rep to a new index
        new_index_map = {}
        for new_idx, rep in enumerate(unique_reps):
            new_index_map[rep] = new_idx

        # Then map each old node -> new node
        old_to_new = {}
        for old_node in range(num_nodes):
            root = representatives[old_node]
            old_to_new[old_node] = new_index_map[root]

        # Construct merged positions:
        # Option 1: Use rep's position
        # Option 2: Use average of all nodes in that cluster
        # We'll do Option 1 for simplicity:
        P_merged = []
        for rep in unique_reps:
            P_merged.append(P[rep])
        P_merged = np.array(P_merged)

        # Update edges
        E_merged = []
        for edge in E:
            new_a = old_to_new[edge[0]]
            new_b = old_to_new[edge[1]]
            if new_a != new_b:
                # Sort the indices to ensure consistent ordering
                sorted_edge = sorted([new_a, new_b])
                E_merged.append(sorted_edge)

        # Remove duplicates by converting to tuples (hashable) and back
        E_merged = list(set(map(tuple, E_merged)))
        E_merged = np.array(E_merged, dtype=int)

        return P_merged, E_merged


    def _is_in_box(self, point):
        """
        Check if a point is strictly inside the bounding box [min, max] for each dimension.
        """
        return np.all(point >= self._bounding_min) and np.all(point <= self._bounding_max)

    def _intersects_box(self, p1, p2):
        """
        In 2D or 3D, check if the line segment p1->p2 intersects the bounding box
        in the interior. The bounding box is [bounding_min, bounding_max].

        For each dimension d:
            - If the segment is parallel to that dimension's axis (delta=0), skip or handle carefully
            - Otherwise, find t_min, t_max for intersections
            - valid intersection if 0 < t < 1 and the other coordinates are in range

        This is the same logic used for 2D, generalized to d=2 or d=3.
        """
        # If either endpoint is in the box, we say it "intersects".
        if self._is_in_box(p1) or self._is_in_box(p2):
            return True

        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        d = p2 - p1

        # We'll search for any valid intersection
        # Param eqn: p1 + t*d, 0 <= t <=1
        for dim_i in range(self.dim):
            Lmin = self._bounding_min[dim_i]
            Lmax = self._bounding_max[dim_i]

            if abs(d[dim_i]) < 1e-14:
                # Segment is parallel in this dimension -> no crossing in that dimension
                continue

            # Solve p1[dim_i] + t*d[dim_i] = Lmin or Lmax
            t1 = (Lmin - p1[dim_i]) / d[dim_i]
            t2 = (Lmax - p1[dim_i]) / d[dim_i]

            for tval in [t1, t2]:
                if 0 <= tval <= 1.0:
                    candidate_point = p1 + tval*d
                    # Check if candidate point is in the box for all dims
                    if np.all(candidate_point >= self._bounding_min) and \
                       np.all(candidate_point <= self._bounding_max):
                        return True
        return False

    def _compute_intersection(self, p_inside, p_outside):
        """
        Given a point p_inside (inside the box) and p_outside (outside),
        compute the intersection point where the line from p_inside
        to p_outside first hits the box boundary.

        We write the point along the segment as:

        \[
        \mathbf{p}_{in} + t \, (\mathbf{p}_{out} - \mathbf{p}_{in})
        \]

        For each dimension i, if \( d_i = \mathbf{p}_{out,i} - \mathbf{p}_{in,i} > 0 \),
        then the candidate intersection is when:

        \[
        \mathbf{p}_{in,i} + t \, d_i = L_{max,i}
        \]

        i.e.,

        \[
        t = \frac{L_{max,i} - \mathbf{p}_{in,i}}{d_i}
        \]

        and if \( d_i < 0 \), then:

        \[
        t = \frac{L_{min,i} - \mathbf{p}_{in,i}}{d_i}
        \]

        The valid \( t \) will be the smallest such candidate (since the ray exits the box at the first boundary it encounters).
        """
        p_inside = np.asarray(p_inside, dtype=float)
        p_outside = np.asarray(p_outside, dtype=float)
        d = p_outside - p_inside

        t_exit = 1.0  # initialize with the endpoint

        for i in range(self.dim):
            # Only consider dimensions where there is movement
            if abs(d[i]) < 1e-14:
                continue
            if d[i] > 0:
                t_candidate = (self._bounding_max[i] - p_inside[i]) / d[i]
            else:  # d[i] < 0
                t_candidate = (self._bounding_min[i] - p_inside[i]) / d[i]

            # We want the smallest t_candidate that is in (0, 1]
            if 0 < t_candidate < t_exit:
                t_exit = t_candidate

        intersection = p_inside + t_exit * d
        return intersection

    def clip_network_to_box(self, node_positions, edge_list):
        """
        Given:
            - node_positions: numpy array of shape (N, dim)
            - edge_list: numpy array of shape (M, 3) where the first two columns are
              integer node indices, and the third column (float) is to be removed.

        The function:
          (1) Removes extra columns from edge_list (if any) and ensures they are int
          (2) Builds a new node list, omitting any nodes outside the box
          (3) For edges that go from inside->outside or outside->inside, computes the
              boundary intersection and creates a new node on the boundary
          (4) Discards edges that connect two outside nodes
          (5) Returns the pruned node_positions and the corresponding updated edge_list

        Returns:
          updated_node_positions, updated_edge_list
        """

        # Make sure edge_list has exactly two integer columns: (i, j)
        edge_list = np.asarray(edge_list)
        if edge_list.shape[1] > 2:
            edge_list = edge_list[:, :2].astype(int)
        else:
            edge_list = edge_list.astype(int)

        # 1) Identify inside vs outside nodes
        #    We'll build a map from old_index -> new_index for nodes that remain.
        inside_mask = np.array([self._is_in_box(pos) for pos in node_positions])
        old_to_new = {}
        updated_node_positions = []

        for old_idx, is_in in enumerate(inside_mask):
            if is_in:
                # Assign a new index and store the original position
                new_idx = len(updated_node_positions)
                old_to_new[old_idx] = new_idx
                updated_node_positions.append(node_positions[old_idx])

        updated_node_positions = np.array(updated_node_positions, dtype=float)

        # A helper to add a brand-new intersection node to updated_node_positions
        # Returns the new node index
        def add_intersection_node(pt):
            nonlocal updated_node_positions
            new_idx = len(updated_node_positions)
            updated_node_positions = np.vstack([updated_node_positions, pt])
            return new_idx

        # 2) Construct the new edge list
        updated_edges = []

        for i, j in edge_list:
            p1 = node_positions[i]
            p2 = node_positions[j]

            inside1 = inside_mask[i]
            inside2 = inside_mask[j]

            if inside1 and inside2:
                # Both nodes are inside -> keep this edge directly
                updated_edges.append((old_to_new[i], old_to_new[j]))

            elif inside1 and not inside2:
                # Edge from inside -> outside; compute intersection
                boundary_pt = self._compute_intersection(p1, p2)
                new_idx = add_intersection_node(boundary_pt)
                # Connect the inside node to the new intersection node
                updated_edges.append((old_to_new[i], new_idx))

            elif not inside1 and inside2:
                # Edge from outside -> inside; compute intersection
                boundary_pt = self._compute_intersection(p2, p1)
                new_idx = add_intersection_node(boundary_pt)
                # Connect the inside node to the new intersection node
                updated_edges.append((old_to_new[j], new_idx))

            else:
                # Both nodes are outside: discard entirely or handle differently if desired
                pass

        # Convert the updated edge list into a NumPy array
        updated_edges = np.array(updated_edges, dtype=int)

        return updated_node_positions, updated_edges


    def prune_network_by_box(self, node_positions, edgelist):
        """
        Prune network to only include edges that lie inside or at least
        intersect the original box.

        Args:
            node_positions (np.ndarray): NxD array of point coordinates
            edgelist (np.ndarray): Ex2 or Ex3 array of edge indices (and optionally lengths)

        Returns:
            (pruned_positions, pruned_edgelist)
        """
        # Extract just the node indices from edgelist, ignoring any additional columns
        edge_indices = edgelist[:, :2].astype(int)

        # 1) Identify nodes that are in the box
        node_in_box = np.array([self._is_in_box(pt) for pt in node_positions])
        nodes_in_box = set(np.where(node_in_box)[0])

        # 2) Expand that set if edges cross the box
        for i, edge in enumerate(edge_indices):
            n1, n2 = edge
            p1, p2 = node_positions[n1], node_positions[n2]
            if self._intersects_box(p1, p2):
                nodes_in_box.add(n1)
                nodes_in_box.add(n2)

        # 3) Build a mapping for the final nodes
        nodes_in_box = sorted(nodes_in_box)
        node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(nodes_in_box)}
        pruned_positions = node_positions[nodes_in_box]

        # 4) Filter and remap edges
        valid_edges = []
        for edge in edge_indices:  # Use edge_indices here instead of edgelist
            n1, n2 = edge  # Now this will work correctly
            if (n1 in node_mapping) and (n2 in node_mapping):
                valid_edges.append([node_mapping[n1], node_mapping[n2]])

        pruned_edgelist = np.array(valid_edges, dtype=int)
        return pruned_positions, pruned_edgelist

    def prune_network_strict(self, node_positions, edgelist):
        """
        Strictly prune network to only include nodes and edges fully within the box.
        Edges that cross the boundary are removed entirely.

        Args:
            node_positions (np.ndarray): NxD array of point coordinates
            edgelist (np.ndarray): Ex2 or Ex3 array of edge indices (and optionally lengths)

        Returns:
            (pruned_positions, pruned_edgelist)
        """
        # Extract just the node indices from edgelist, ignoring any additional columns
        edge_indices = edgelist[:, :2].astype(int)

        # Keep only nodes strictly in the box
        node_in_box = np.array([self._is_in_box(pt) for pt in node_positions])
        in_box_indices = np.where(node_in_box)[0]

        # Map old -> new index
        node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(in_box_indices)}
        pruned_positions = node_positions[in_box_indices]

        # Next, for each edge, we accept it only if:
        #   (1) both endpoints in box
        #   (2) the edge does NOT cross outside
        valid_edges = []
        for (n1, n2) in edge_indices:
            if (n1 in node_mapping) and (n2 in node_mapping):
                p1 = node_positions[n1]
                p2 = node_positions[n2]

                crosses_interior = self._crosses_box_interior(p1, p2)
                if not crosses_interior:
                    valid_edges.append([node_mapping[n1], node_mapping[n2]])

        pruned_edgelist = np.array(valid_edges, dtype=int)
        return pruned_positions, pruned_edgelist

    def _crosses_box_interior(self, p1, p2):
        """
        Helper to check if a segment p1->p2 goes outside the box in the interior (0<t<1).
        If it does, return True. Otherwise False.

        If both points are inside, we see if there's an intersection that
        occurs strictly for 0 < t < 1 in *any* dimension that would push it outside.
        """
        p1 = np.asarray(p1, dtype=float)
        p2 = np.asarray(p2, dtype=float)
        d = p2 - p1
        # If either endpoint is outside, we skip (that edge won't be considered anyway).
        if (not self._is_in_box(p1)) or (not self._is_in_box(p2)):
            return True  # it "crosses" by definition

        # Check param t for each face in each dimension
        for dim_i in range(self.dim):
            Lmin = self._bounding_min[dim_i]
            Lmax = self._bounding_max[dim_i]

            if abs(d[dim_i]) < 1e-14:
                # segment is parallel to that dimension
                continue

            # Potential intersections at Lmin or Lmax
            t1 = (Lmin - p1[dim_i]) / d[dim_i]
            t2 = (Lmax - p1[dim_i]) / d[dim_i]

            # If 0 < t < 1, that means it crosses or touches that boundary
            # Check if at that t, the entire point is inside or not
            for tval in [t1, t2]:
                # We only care about interior intersection
                if 0 < tval < 1:
                    candidate = p1 + tval * d
                    # If that candidate is actually outside in any dimension
                    # it means the line left the box
                    if not self._is_in_box(candidate):
                        return True
        return False

    def gabriel_graph(self, points=None):
        """
        Compute the Gabriel graph for a given point set in 2D or 3D.

        Parameters
        ----------
        points : (N, D) numpy array, optional
            The point set to compute the Gabriel graph for.
            If None, uses the class's stored points.

        Returns
        -------
        (points, edge_array):
            points: (N, D) same as input
            edge_array: (M, 3) with each row [node1, node2, edge_length]
        """
        if points is None:
            points = self.points
            tree = self.tree
            tri = self.tri
        else:
            tree = cKDTree(points)
            tri = Delaunay(points)

        simplices = tri.simplices
        d = points.shape[1]

        # Collect edges from simplices
        if d == 2:
            edges = np.vstack([
                simplices[:, [0, 1]],
                simplices[:, [1, 2]],
                simplices[:, [2, 0]]
            ])
        else:  # 3D
            edges = np.vstack([
                simplices[:, [0, 1]],
                simplices[:, [0, 2]],
                simplices[:, [0, 3]],
                simplices[:, [1, 2]],
                simplices[:, [1, 3]],
                simplices[:, [2, 3]]
            ])

        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)

        i, j = edges[:, 0], edges[:, 1]
        points_i, points_j = points[i], points[j]
        midpoints = (points_i + points_j) / 2.0
        radii = 0.5 * np.linalg.norm(points_i - points_j, axis=1)

        idx_list = tree.query_ball_point(midpoints, radii)

        edge_list = []
        for k in range(len(edges)):
            # The set below excludes the endpoints themselves
            idx = set(idx_list[k]) - {i[k], j[k]}
            # If there are no other points in that "ball", it's an edge
            if not idx:
                edge_length = np.linalg.norm(points[i[k]] - points[j[k]])
                edge_list.append([i[k], j[k], edge_length])

        return points, np.array(edge_list, dtype=float)

    def delaunay_tessellation(self, points=None):
        """
        Compute the Delaunay tessellation for a given 2D or 3D point set.

        Parameters
        ----------
        points : (N, D) numpy array, optional
            The point set to compute the Delaunay for.
            If None, uses self.points

        Returns
        -------
        (points, edge_array):
            points: (N, D)
            edge_array: (M, 3) each row is [node1, node2, edge_length]
        """
        if points is None:
            points = self.points
            tri = self.tri
        else:
            tri = Delaunay(points)

        d = points.shape[1]
        simplices = tri.simplices
        if d == 2:
            edges = np.vstack([
                simplices[:, [0, 1]],
                simplices[:, [1, 2]],
                simplices[:, [2, 0]]
            ])
        else:  # 3D
            edges = np.vstack([
                simplices[:, [0, 1]],
                simplices[:, [0, 2]],
                simplices[:, [0, 3]],
                simplices[:, [1, 2]],
                simplices[:, [1, 3]],
                simplices[:, [2, 3]]
            ])

        edges = np.sort(edges, axis=1)
        edges = np.unique(edges, axis=0)

        edge_vectors = points[edges[:, 1]] - points[edges[:, 0]]
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)

        return points, np.column_stack((edges.astype(int), edge_lengths))

    def delaunay_centroidal(self, points=None):
        """
        Compute centroids of Delaunay simplices and connect neighboring simplices.

        Parameters
        ----------
        points : (N, D) optional
            If None, uses self.points

        Returns
        -------
        (centroids, edge_array):
            centroids: (M, D) array of simplex centroids
            edge_array: (K, 3) each row [centroid_index1, centroid_index2, length]
        """
        if points is None:
            points = self.points
            tri = self.tri
        else:
            tri = Delaunay(points)

        simplices = tri.simplices
        centroids = np.mean(points[simplices], axis=1)
        neighbors = tri.neighbors

        edge_set = set()
        for simplex_index, nbrs in enumerate(neighbors):
            for neighbor_index in nbrs:
                if neighbor_index != -1:
                    edge = tuple(sorted((simplex_index, neighbor_index)))
                    edge_set.add(edge)

        edges = np.array(list(edge_set), dtype=int)
        edge_vectors = centroids[edges[:, 1]] - centroids[edges[:, 0]]
        edge_lengths = np.linalg.norm(edge_vectors, axis=1)
        edge_array = np.column_stack([edges, edge_lengths])

        return centroids, edge_array

    def voronoi_tessellation(self, points=None):
        """
        Compute the Voronoi tessellation for 2D or 3D points by
        using the dual of the Delaunay. In 3D, `Voronoi` from SciPy
        may produce ridges/polygons or ridges/polytopes. Here we do
        a simplified approach for edges only, ignoring infinite ridges.

        Returns
        -------
        (voronoi_vertices, edge_array):
            voronoi_vertices: (M, D) array of vertex coordinates
            edge_array: (K, 3) each row [vertex1, vertex2, length]
        """
        if points is None:
            points = self.points
            tri = self.tri
        else:
            tri = Delaunay(points)

        vor = Voronoi(points)
        # Convert vertices to float array and ensure correct shape
        node_positions = np.array(vor.vertices, dtype=float)

        edges = []
        # 'ridge_vertices' is a list of vertices for each D-1 dimensional ridge
        # In 2D, each ridge is an edge. In 3D, each ridge is typically a polygon.
        # We'll store only edges that do not go to infinity.
        for ridge in vor.ridge_vertices:
            # 2D: typically length=2 for each ridge
            # 3D: length can be more if it's a polygon
            # We'll connect consecutive vertices in the polygon if none are -1
            if -1 in ridge:
                continue
            if len(ridge) == 2:
                # typical 2D ridge
                v1, v2 = ridge
                p1 = node_positions[v1]
                p2 = node_positions[v2]
                length = np.linalg.norm(p1 - p2)
                edges.append([v1, v2, length])
            else:
                # If more than 2 vertices (3D polygon), connect them in a cycle
                for i in range(len(ridge)):
                    v1 = ridge[i]
                    v2 = ridge[(i+1) % len(ridge)]
                    p1 = node_positions[v1]
                    p2 = node_positions[v2]
                    length = np.linalg.norm(p1 - p2)
                    edges.append([v1, v2, length])

        edge_array = np.array(edges)
        return node_positions, edge_array

    # --------------------------- Periodic versions ---------------------------

    def periodic_delaunay_tessellation(self):
        """
        Generate a Delaunay tessellation on periodically replicated points,
        then prune them back to the original box, wrap them, and merge duplicates.

        Returns:
            (merged_nodes, merged_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        nodes, edges = self.delaunay_tessellation(replicas)

        pruned_nodes, pruned_edges = self.prune_network_by_box(nodes, edges)
        wrapped_nodes = self.wrap_periodic(pruned_nodes)
        merged_nodes, merged_edges = self.merge_nearby_nodes(wrapped_nodes, pruned_edges)

        dists = self.compute_edge_distances(merged_nodes, merged_edges)
        merged_edges = np.column_stack((merged_edges, dists))
        return merged_nodes, merged_edges

    def periodic_gabriel_graph(self):
        """
        Generate a Gabriel graph on periodically replicated points.

        Returns:
            (merged_nodes, merged_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        nodes, edges = self.gabriel_graph(replicas)

        pruned_nodes, pruned_edges = self.prune_network_by_box(nodes, edges)
        wrapped_nodes = self.wrap_periodic(pruned_nodes)
        merged_nodes, merged_edges = self.merge_nearby_nodes(wrapped_nodes, pruned_edges)

        dists = self.compute_edge_distances(merged_nodes, merged_edges)
        merged_edges = np.column_stack((merged_edges, dists))
        return merged_nodes, merged_edges

    def periodic_delaunay_centroidal(self):
        """
        Generate a centroidal Delaunay on periodically replicated points.

        Returns:
            (merged_nodes, merged_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        nodes, edges = self.delaunay_centroidal(replicas)

        pruned_nodes, pruned_edges = self.prune_network_by_box(nodes, edges)
        wrapped_nodes = self.wrap_periodic(pruned_nodes)
        merged_nodes, merged_edges = self.merge_nearby_nodes(wrapped_nodes, pruned_edges)

        dists = self.compute_edge_distances(merged_nodes, merged_edges)
        merged_edges = np.column_stack((merged_edges, dists))
        return merged_nodes, merged_edges

    def periodic_voronoi_tessellation(self):
        """
        Generate a Voronoi tessellation on periodically replicated points.

        Returns:
            (merged_nodes, merged_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        nodes, edges = self.voronoi_tessellation(replicas)

        pruned_nodes, pruned_edges = self.prune_network_by_box(nodes, edges)
        wrapped_nodes = self.wrap_periodic(pruned_nodes)
        merged_nodes, merged_edges = self.merge_nearby_nodes(wrapped_nodes, pruned_edges)

        dists = self.compute_edge_distances(merged_nodes, merged_edges)
        merged_edges = np.column_stack((merged_edges, dists))
        return merged_nodes, merged_edges

    # --------------------------- Strict versions ---------------------------

    def strict_delaunay_tessellation(self):
        """
        Compute Delaunay tessellation on periodic replicas, but strictly prune
        to box boundaries (removing edges that cross the boundary).

        Returns:
            (pruned_nodes, pruned_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.delaunay_tessellation(replicas)

        pruned_nodes, pruned_edges = self.prune_network_strict(replica_nodes, replica_edges)
        dists = self.compute_edge_distances(pruned_nodes, pruned_edges)
        pruned_edges = np.column_stack((pruned_edges, dists))

        return pruned_nodes, pruned_edges, replica_nodes, replica_edges

    def strict_gabriel_graph(self):
        """
        Compute Gabriel graph on periodic replicas, then strictly prune
        to box boundaries.

        Returns:
            (pruned_nodes, pruned_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.gabriel_graph(replicas)

        pruned_nodes, pruned_edges = self.prune_network_strict(replica_nodes, replica_edges)
        dists = self.compute_edge_distances(pruned_nodes, pruned_edges)
        pruned_edges = np.column_stack((pruned_edges, dists))

        return pruned_nodes, pruned_edges, replica_nodes, replica_edges

    def strict_delaunay_centroidal(self):
        """
        Compute centroidal Delaunay on periodic replicas, then strictly prune
        to box boundaries.

        Returns:
            (pruned_nodes, pruned_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.delaunay_centroidal(replicas)

        pruned_nodes, pruned_edges = self.prune_network_strict(replica_nodes, replica_edges)
        dists = self.compute_edge_distances(pruned_nodes, pruned_edges)
        pruned_edges = np.column_stack((pruned_edges, dists))

        return pruned_nodes, pruned_edges, replica_nodes, replica_edges

    def strict_voronoi_tessellation(self):
        """
        Compute Voronoi tessellation on periodic replicas, then strictly prune
        to box boundaries.

        Returns:
            (pruned_nodes, pruned_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.voronoi_tessellation(replicas)

        pruned_nodes, pruned_edges = self.prune_network_strict(replica_nodes, replica_edges)
        dists = self.compute_edge_distances(pruned_nodes, pruned_edges)
        pruned_edges = np.column_stack((pruned_edges, dists))

        return pruned_nodes, pruned_edges, replica_nodes, replica_edges

    def clipped_delaunay_tessellation(self):
        """
        Compute Delaunay tessellation on periodic replicas, then clip edges
        at box boundaries (truncating edges that cross the boundary).
        First prunes the network to relevant edges, then clips remaining edges
        at the box boundaries.

        Returns:
            (clipped_nodes, clipped_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.delaunay_tessellation(replicas)

        # First prune to relevant edges
        pruned_nodes, pruned_edges = self.prune_network_by_box(replica_nodes, replica_edges)
        # Then clip the remaining edges at boundaries
        clipped_nodes, clipped_edges = self.clip_network_to_box(pruned_nodes, pruned_edges)
        dists = self.compute_edge_distances(clipped_nodes, clipped_edges)
        clipped_edges = np.column_stack((clipped_edges, dists))

        return clipped_nodes, clipped_edges, replica_nodes, replica_edges

    def clipped_gabriel_graph(self):
        """
        Compute Gabriel graph on periodic replicas, then clip edges
        at box boundaries. First prunes the network to relevant edges,
        then clips remaining edges at the box boundaries.

        Returns:
            (clipped_nodes, clipped_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.gabriel_graph(replicas)

        # First prune to relevant edges
        pruned_nodes, pruned_edges = self.prune_network_by_box(replica_nodes, replica_edges)
        # Then clip the remaining edges at boundaries
        clipped_nodes, clipped_edges = self.clip_network_to_box(pruned_nodes, pruned_edges)
        dists = self.compute_edge_distances(clipped_nodes, clipped_edges)
        clipped_edges = np.column_stack((clipped_edges, dists))

        return clipped_nodes, clipped_edges, replica_nodes, replica_edges

    def clipped_delaunay_centroidal(self):
        """
        Compute centroidal Delaunay on periodic replicas, then clip edges
        at box boundaries. First prunes the network to relevant edges,
        then clips remaining edges at the box boundaries.

        Returns:
            (clipped_nodes, clipped_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.delaunay_centroidal(replicas)

        # First prune to relevant edges
        pruned_nodes, pruned_edges = self.prune_network_by_box(replica_nodes, replica_edges)
        # Then clip the remaining edges at boundaries
        clipped_nodes, clipped_edges = self.clip_network_to_box(pruned_nodes, pruned_edges)
        dists = self.compute_edge_distances(clipped_nodes, clipped_edges)
        clipped_edges = np.column_stack((clipped_edges, dists))

        return clipped_nodes, clipped_edges, replica_nodes, replica_edges

    def clipped_voronoi_tessellation(self):
        """
        Compute Voronoi tessellation on periodic replicas, then clip edges
        at box boundaries. First prunes the network to relevant edges,
        then clips remaining edges at the box boundaries.

        Returns:
            (clipped_nodes, clipped_edges, replica_nodes, replica_edges)
        """
        points = self.points
        replicas = self.create_periodic_replicas(points)
        replica_nodes, replica_edges = self.voronoi_tessellation(replicas)

        # First prune to relevant edges
        pruned_nodes, pruned_edges = self.prune_network_by_box(replica_nodes, replica_edges)
        # Then clip the remaining edges at boundaries
        clipped_nodes, clipped_edges = self.clip_network_to_box(pruned_nodes, pruned_edges)
        dists = self.compute_edge_distances(clipped_nodes, clipped_edges)
        clipped_edges = np.column_stack((clipped_edges, dists))

        return clipped_nodes, clipped_edges, replica_nodes, replica_edges
