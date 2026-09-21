"""
measures.py

This module provides network analysis tools for computing various geometric and topological
measures on networks. It includes methods for calculating effective resistance,
graph mass, and different types of curvatures (Forman, Ollivier-Ricci).

Key Features:
- Effective resistance computation using sparse matrices
- Graph mass calculation
- Multiple curvature measures (Forman, Ollivier-Ricci)
- Node-based curvature aggregation
"""

import numpy as np
import networkx as nx
import ot
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components, dijkstra
from typing import Union, Tuple, Optional, List

class Network_Measures:
    """
    A class containing methods for computing various geometric and topological
    measures on networks.

    This class provides tools for analyzing network structure through different
    mathematical lenses, including effective resistance, graph mass, and various
    curvature measures.
    """

    def __init__(self):
        """Initialize the Network_Measures class."""
        pass

    def compute_graph_mass(self, edge_list: np.ndarray) -> float:
        """
        Compute the total mass of a graph based on edge weights.

        The mass is computed as the sum of reciprocal edge weights.

        Parameters
        ----------
        edge_list : np.ndarray
            Array of shape (m, 3) where each row is [node1, node2, weight]

        Returns
        -------
        float
            The total mass of the graph

        Examples
        --------
        >>> edges = np.array([[0, 1, 2.0], [1, 2, 3.0]])
        >>> measures = Network_Measures()
        >>> mass = measures.compute_graph_mass(edges)
        """
        weights = 1 / np.array(edge_list[:,2])
        return np.sum(weights)

    def compute_effective_resistance(self, edge_list: np.ndarray) -> float:
        """
        Compute the Total Effective Resistance of a graph using sparse matrices.

        This method uses efficient sparse matrix operations to compute the
        effective resistance, which measures the overall connectivity of the network.

        Parameters
        ----------
        edge_list : np.ndarray
            Array of shape (m, 3) where each row contains [node1, node2, weight]
            Node indices should be 0-based and contiguous

        Returns
        -------
        float
            The Total Effective Resistance of the graph

        Raises
        ------
        ValueError
            If the graph is not connected or edge_list format is invalid
        MemoryError
            If the graph is too large for dense matrix operations

        Notes
        -----
        The effective resistance is computed using the pseudoinverse of the
        graph Laplacian. For very large graphs, this can be computationally intensive.
        """
        if edge_list.ndim != 2 or edge_list.shape[1] != 3:
            raise ValueError("edge_list must be a 2D array with shape (m, 3)")

        # Extract nodes and compute weights (inverse of edge length)
        node1 = edge_list[:, 0].astype(int)
        node2 = edge_list[:, 1].astype(int)
        weights = 1 / edge_list[:, 2]
        num_nodes = max(node1.max(), node2.max()) + 1

        # Construct sparse adjacency matrix
        adj = sp.coo_matrix(
            (weights, (node1, node2)),
            shape=(num_nodes, num_nodes)
        )

        # Make adjacency matrix symmetric
        adj = adj + adj.T.multiply(adj.T > adj) - adj.multiply(adj.T > adj)
        adj = adj.tocsr()

        # Compute degree matrix and Laplacian
        degrees = np.array(adj.sum(axis=1)).flatten()
        laplacian = sp.diags(degrees) - adj

        # Verify graph connectivity using breadth-first search instead of eigenvalues
        G = nx.from_scipy_sparse_array(adj)
        if not nx.is_connected(G):
            raise ValueError("Graph is not connected")

        # Compute pseudoinverse and effective resistance
        try:
            L_dense = laplacian.toarray()
            eigenvals, eigenvecs = np.linalg.eigh(L_dense)
            non_zero_eigenvals = eigenvals[1:]  # Exclude zero eigenvalue
            trace_L_pseudo = np.sum(1.0 / non_zero_eigenvals)
            R_total = num_nodes * trace_L_pseudo
            return R_total

        except MemoryError:
            raise MemoryError("Graph too large for dense matrix operations")
        except Exception as e:
            raise RuntimeError(f"Error in computation: {e}")

    def forman_ricci_curvatures(self, edge_array: np.ndarray) -> List[float]:
        """
        Compute Forman-Ricci curvature for each edge in the graph.

        Parameters
        ----------
        edge_array : np.ndarray
            Array of shape (m, 3) containing [node1, node2, weight] for each edge

        Returns
        -------
        List[float]
            List of Forman-Ricci curvatures for each edge
        """
        edges = edge_array
        node_edges = {}

        # Build edge adjacency dictionary
        for idx, edge in enumerate(edges):
            v1, v2, _ = edge
            if v1 not in node_edges:
                node_edges[v1] = []
            if v2 not in node_edges:
                node_edges[v2] = []
            node_edges[v1].append(idx)
            node_edges[v2].append(idx)

        # Compute curvatures
        curvatures = []
        for idx, edge in enumerate(edges):
            v1, v2, w_e = edge
            w_e = float(w_e)

            # Compute contributions from adjacent edges
            sum_v1 = sum(1.0 / (w_e * float(edges[e_idx][2])) ** 0.5
                        for e_idx in node_edges[v1] if e_idx != idx)
            sum_v2 = sum(1.0 / (w_e * float(edges[e_idx][2])) ** 0.5
                        for e_idx in node_edges[v2] if e_idx != idx)

            curvature = 2 - w_e * (sum_v1 + sum_v2)
            curvatures.append(curvature)

        return curvatures

    def node_curvatures(self, edge_array: np.ndarray) -> np.ndarray:
        """
        Compute curvature values for each node by averaging incident edge curvatures.

        Parameters
        ----------
        edge_array : np.ndarray
            Array of shape (m, 3) containing [node1, node2, weight] for each edge

        Returns
        -------
        np.ndarray
            Array of node curvatures indexed by node ID
        """
        # Find maximum node index
        max_node = int(max(edge_array[:, :2].max(), 0))
        curvature_array = np.zeros(max_node + 1, dtype=np.float64)

        # Build node-edge adjacency dictionary
        node_edges = {}
        for idx, edge in enumerate(edge_array):
            v1, v2, _ = map(int, edge[:2])
            for v in (v1, v2):
                if v not in node_edges:
                    node_edges[v] = []
                node_edges[v].append(idx)

        # Compute edge curvatures
        edge_curvatures = self.forman_ricci_curvatures(edge_array)

        # Average edge curvatures for each node
        for node, incident_edges in node_edges.items():
            if incident_edges:  # Skip isolated nodes
                node_curv = np.mean([edge_curvatures[e_idx] for e_idx in incident_edges])
                curvature_array[node] = node_curv

        return curvature_array

    def ollivier_ricci_curvature(
        self,
        edge_list: np.ndarray,
        alpha: float = 0,
        proc: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute weighted Ollivier-Ricci curvature for each edge.

        The input edge weights are geometric lengths. The neighbor probability
        measure assigns mass in proportion to inverse edge length, while both
        the Wasserstein transport cost and the curvature denominator use the
        weighted shortest-path metric induced by geometric edge lengths.

        Parameters
        ----------
        edge_list : np.ndarray
            Array of shape (m, 3) containing [node1, node2, weight] for each edge
        alpha : float, optional
            Idleness probability placed on the source node (default: 0).
        proc : int, optional
            Retained for backward compatibility. Parallelism is managed by the
            calling data-generation scripts rather than inside one graph.

        Returns
        -------
        np.ndarray
            Array of shape (m, 3) containing [node1, node2, curvature] for each edge
        """
        del proc
        edges = np.asarray(edge_list, dtype=np.float64)
        if edges.ndim != 2 or edges.shape[1] != 3 or len(edges) == 0:
            raise ValueError("edge_list must have shape (number_of_edges, 3)")
        if not np.all(np.isfinite(edges)):
            raise ValueError("edge_list contains a non-finite value")
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must satisfy 0 <= alpha < 1")

        node_columns = edges[:, :2]
        if not np.all(node_columns == np.floor(node_columns)):
            raise ValueError("node identifiers must be integers")
        if np.any(node_columns < 0):
            raise ValueError("node identifiers must be nonnegative")
        if np.any(node_columns[:, 0] == node_columns[:, 1]):
            raise ValueError("self-loops are not supported")
        if np.any(edges[:, 2] <= 0.0):
            raise ValueError("edge lengths must be strictly positive")

        undirected_edges = np.sort(node_columns.astype(np.int64), axis=1)
        if len(np.unique(undirected_edges, axis=0)) != len(undirected_edges):
            raise ValueError("parallel or duplicate undirected edges are not supported")

        original_u = edges[:, 0].astype(np.int64)
        original_v = edges[:, 1].astype(np.int64)
        nodes = np.unique(np.concatenate((original_u, original_v)))
        u = np.searchsorted(nodes, original_u)
        v = np.searchsorted(nodes, original_v)
        lengths = edges[:, 2]
        number_of_nodes = len(nodes)

        length_adjacency = sp.csr_matrix(
            (
                np.concatenate((lengths, lengths)),
                (np.concatenate((u, v)), np.concatenate((v, u))),
            ),
            shape=(number_of_nodes, number_of_nodes),
        )
        component_count = connected_components(
            length_adjacency, directed=False, return_labels=False
        )
        if component_count != 1:
            raise ValueError(
                f"graph must be connected; found {component_count} components"
            )
        distances = dijkstra(length_adjacency, directed=False)

        neighbors = [[] for _ in range(number_of_nodes)]
        conductances = [[] for _ in range(number_of_nodes)]
        for source, target, length in zip(u, v, lengths):
            conductance = 1.0 / length
            neighbors[source].append(int(target))
            conductances[source].append(float(conductance))
            neighbors[target].append(int(source))
            conductances[target].append(float(conductance))

        supports = []
        masses = []
        for node, (node_neighbors, node_conductances) in enumerate(
            zip(neighbors, conductances)
        ):
            support = np.asarray(node_neighbors, dtype=np.int64)
            mass = np.asarray(node_conductances, dtype=np.float64)
            mass = (1.0 - alpha) * mass / mass.sum()
            if alpha > 0.0:
                support = np.append(support, node)
                mass = np.append(mass, alpha)
            supports.append(support)
            masses.append(mass)

        result = np.empty_like(edges)
        result[:, :2] = edges[:, :2]
        denominators = distances[u, v]
        if np.any(~np.isfinite(denominators)) or np.any(denominators <= 0.0):
            raise ValueError("invalid weighted shortest-path denominator")

        for edge_index, (source, target, denominator) in enumerate(
            zip(u, v, denominators)
        ):
            transport_costs = distances[np.ix_(supports[source], supports[target])]
            wasserstein_distance = float(
                ot.emd2(
                    masses[source],
                    masses[target],
                    transport_costs,
                    numThreads=1,
                )
            )
            result[edge_index, 2] = 1.0 - wasserstein_distance / denominator

        return result

    def analyze_graph_structure(self, edges: np.ndarray, n_nodes: int, graph_type: str = "") -> None:
        """
        Analyze the structural properties of the graph that might affect mixing time.
        """
        # Convert to NetworkX graph for analysis
        G = nx.Graph()
        for u, v, w in edges:
            G.add_edge(int(u), int(v), weight=float(w))

        print(f"\nGraph Structure Analysis for {graph_type}:")
        print(f"Basic Properties:")
        print(f"  Nodes: {n_nodes}")
        print(f"  Edges: {len(edges)}")
        print(f"  Average degree: {2*len(edges)/n_nodes:.2f}")

        # Connectivity analysis
        components = list(nx.connected_components(G))
        print(f"\nConnectivity:")
        print(f"  Number of components: {len(components)}")
        print(f"  Largest component size: {len(max(components, key=len))}")

        if len(components) == 1:
            # Only compute these if graph is connected
            print(f"\nPath Properties:")
            diameter = nx.diameter(G)
            avg_path = nx.average_shortest_path_length(G, weight='weight')
            print(f"  Diameter: {diameter}")
            print(f"  Average path length: {avg_path:.4f}")

            # Clustering and structure
            clustering = nx.average_clustering(G)
            print(f"\nClustering Properties:")
            print(f"  Average clustering coefficient: {clustering:.4f}")

            # Degree distribution stats
            degrees = [d for _, d in G.degree()]
            print(f"\nDegree Distribution:")
            print(f"  Min degree: {min(degrees)}")
            print(f"  Max degree: {max(degrees)}")
            print(f"  Std dev of degrees: {np.std(degrees):.4f}")

        return G

    def compute_mixing_time_sparse_weighted(
        self,
        edges: np.ndarray,
        n_nodes: int,
        epsilon: float = 1e-3,
        max_iter: int = 2000,
        debug: bool = True
    ) -> Optional[int]:
        """Enhanced version with detailed diagnostics"""
        if debug:
            G = self.analyze_graph_structure(edges, n_nodes)

        # Build sparse adjacency structure with weights
        row, col, data = [], [], []
        deg = np.zeros(n_nodes, dtype=np.float64)

        for u, v, length in edges:
            u, v = int(u), int(v)
            weight = 1.0 / length

            row.extend([u, v])
            col.extend([v, u])
            data.extend([weight, weight])
            deg[u] += weight
            deg[v] += weight

        # Create sparse matrices
        adjacency_sparse = sp.coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
        adjacency_csr = adjacency_sparse.tocsr()

        if debug:
            print("\nTransition Matrix Properties:")
            print(f"  Max transition probability: {max(data)/min(deg[deg>0]):.6f}")
            print(f"  Min transition probability: {min(data)/max(deg):.6f}")
            print(f"  Probability ratio (max/min): {(max(data)*max(deg))/(min(data)*min(deg[deg>0])):.6f}")

        # Compute stationary distribution
        total_weight = deg.sum()
        pi = deg / total_weight

        if debug:
            print("\nStationary Distribution Properties:")
            print(f"  Max probability: {np.max(pi):.6f}")
            print(f"  Min probability: {np.min(pi[pi>0]):.6f}")
            print(f"  Number of zero probabilities: {np.sum(pi==0)}")

        # Power iteration with enhanced diagnostics
        p = np.ones(n_nodes) / n_nodes
        last_distance = float('inf')
        best_distance = float('inf')
        stall_count = 0

        convergence_history = []

        for t in range(max_iter):
            p_next = np.zeros(n_nodes, dtype=np.float64)

            for i in range(n_nodes):
                if deg[i] > 0:
                    start, end = adjacency_csr.indptr[i:i+2]
                    for idx in range(start, end):
                        j = adjacency_csr.indices[idx]
                        w_ij = adjacency_csr.data[idx]
                        p_next[j] += p[i] * w_ij * (1.0/deg[i])

            # Normalize to prevent numerical drift
            p_next = p_next / np.sum(p_next)

            distance = 0.5 * np.sum(np.abs(p_next - pi))
            convergence_history.append(distance)

            # Track best distance and report progress
            best_distance = min(best_distance, distance)

            if debug and (t % 100 == 0 or t < 10):
                print(f"  Iteration {t}: distance = {distance:.6f}")
                if t > 0:
                    improvement = (convergence_history[-2] - distance) / convergence_history[-2]
                    print(f"    Improvement: {improvement:.2%}")

            if distance < epsilon:
                if debug:
                    print(f"\nConverged after {t+1} iterations")
                    print(f"Final distance: {distance:.6f}")
                return t + 1

            if distance >= last_distance:
                stall_count += 1
            else:
                stall_count = 0

            if stall_count > 50 and best_distance < epsilon * 10:
                if debug:
                    print(f"\nEarly convergence at {t+1} iterations")
                    print(f"Best distance achieved: {best_distance:.6f}")
                return t + 1

            last_distance = distance
            p = p_next

        if best_distance < epsilon * 10:
            if debug:
                print(f"\nPartial convergence after {max_iter} iterations")
                print(f"Best distance achieved: {best_distance:.6f}")
            return max_iter

        if debug:
            print(f"\nFailed to converge after {max_iter} iterations")
            print(f"Final distance: {distance:.6f}")
            print(f"Best distance achieved: {best_distance:.6f}")
            print("\nConvergence behavior:")
            print(f"  Initial distance: {convergence_history[0]:.6f}")
            print(f"  Final distance: {convergence_history[-1]:.6f}")
            print(f"  Best distance: {best_distance:.6f}")
            print(f"  Number of stalls: {stall_count}")

        return None

    def compute_mixing_time_weighted_worst_case_exact(
        self,
        edges: np.ndarray,
        n_nodes: int,
        epsilon: float = 1e-3,
        max_steps: int = 1_000_000_000_000,
    ) -> int:
        """Compute the exact worst-start mixing time of a standard walk.

        Edge weights are the reciprocals of the supplied edge lengths. The
        returned value is the first integer ``t`` for which the distribution
        from every starting node is within ``epsilon`` total-variation
        distance of the stationary distribution.

        The weighted transition matrix is reversible, so its powers are
        evaluated through the eigendecomposition of its symmetric conjugate.
        A doubling search followed by binary search identifies the first
        qualifying time without evolving each distribution one step at a
        time. A standard walk on a connected bipartite graph is periodic and
        has no finite mixing time; that case raises ``RuntimeError`` instead
        of returning a truncated value.
        """
        if not 0 < epsilon < 1:
            raise ValueError("epsilon must lie strictly between 0 and 1")
        if n_nodes < 2:
            return 0

        weighted_adjacency = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for u, v, length in edges:
            u, v = int(u), int(v)
            length = float(length)
            if length <= 0 or not np.isfinite(length):
                raise ValueError("edge lengths must be finite and positive")
            weight = 1.0 / length
            weighted_adjacency[u, v] += weight
            weighted_adjacency[v, u] += weight

        degrees = weighted_adjacency.sum(axis=1)
        if np.any(degrees <= 0):
            raise ValueError("the graph contains an isolated node")

        sparse_adjacency = sp.csr_matrix(weighted_adjacency)
        n_components = sp.csgraph.connected_components(
            sparse_adjacency, directed=False, return_labels=False
        )
        if n_components != 1:
            raise ValueError("the graph is not connected")
        if nx.is_bipartite(nx.from_scipy_sparse_array(sparse_adjacency)):
            raise RuntimeError(
                "the exact standard walk is periodic because the graph is bipartite"
            )

        sqrt_degrees = np.sqrt(degrees)
        symmetric_transition = weighted_adjacency / (
            sqrt_degrees[:, None] * sqrt_degrees[None, :]
        )
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric_transition)
        eigenvalues = np.clip(eigenvalues, -1.0, 1.0)
        stationary = degrees / degrees.sum()
        degree_ratio = sqrt_degrees[None, :] / sqrt_degrees[:, None]

        def worst_tv_distance(time: int) -> float:
            symmetric_power = (
                eigenvectors * np.power(eigenvalues, time)
            ) @ eigenvectors.T
            transition_power = symmetric_power * degree_ratio
            distances = 0.5 * np.abs(
                transition_power - stationary[None, :]
            ).sum(axis=1)
            return float(distances.max())

        if worst_tv_distance(0) <= epsilon:
            return 0

        upper = 1
        while worst_tv_distance(upper) > epsilon:
            if upper >= max_steps:
                raise RuntimeError(
                    f"walk did not mix by the maximum of {max_steps} steps"
                )
            upper = min(2 * upper, max_steps)

        lower = 0
        while lower + 1 < upper:
            midpoint = (lower + upper) // 2
            if worst_tv_distance(midpoint) <= epsilon:
                upper = midpoint
            else:
                lower = midpoint

        return upper

    def compute_mixing_time_sparse_from_weights(
        self,
        edges_uv: np.ndarray,
        weights: np.ndarray,
        n_nodes: int,
        epsilon: float = 1e-3,
        max_iter: int = 2000,
    ) -> Optional[int]:
        """
        Mixing time via power iteration on a weighted random walk, using
        explicit edge weights instead of deriving them from 1/length.

        Mirrors compute_mixing_time_sparse_weighted exactly, so results are
        directly comparable — only the weighting differs.

        Parameters
        ----------
        edges_uv : np.ndarray
            Shape (m, 2) array of (u, v) endpoint indices.
        weights : np.ndarray
            Shape (m,) array of strictly positive edge weights.
        """
        if np.any(weights <= 0):
            raise ValueError("All edge weights must be strictly positive")

        row, col, data = [], [], []
        deg = np.zeros(n_nodes, dtype=np.float64)

        for (u, v), w in zip(edges_uv.astype(int), weights):
            w = float(w)
            row.extend([u, v])
            col.extend([v, u])
            data.extend([w, w])
            deg[u] += w
            deg[v] += w

        adjacency_sparse = sp.coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
        adjacency_csr = adjacency_sparse.tocsr()

        total_weight = deg.sum()
        pi = deg / total_weight

        p = np.ones(n_nodes) / n_nodes
        last_distance = float('inf')
        best_distance = float('inf')
        stall_count = 0

        for t in range(max_iter):
            p_next = np.zeros(n_nodes, dtype=np.float64)
            for i in range(n_nodes):
                if deg[i] > 0:
                    start, end = adjacency_csr.indptr[i:i + 2]
                    for idx in range(start, end):
                        j = adjacency_csr.indices[idx]
                        w_ij = adjacency_csr.data[idx]
                        p_next[j] += p[i] * w_ij * (1.0 / deg[i])

            p_next = p_next / np.sum(p_next)
            distance = 0.5 * np.sum(np.abs(p_next - pi))
            best_distance = min(best_distance, distance)

            if distance < epsilon:
                return t + 1

            if distance >= last_distance:
                stall_count += 1
            else:
                stall_count = 0

            if stall_count > 50 and best_distance < epsilon * 10:
                return t + 1

            last_distance = distance
            p = p_next

        if best_distance < epsilon * 10:
            return max_iter

        return None

    def compute_mixing_time_sparse_unweighted(
        self,
        edges: np.ndarray,
        n_nodes: int,
        epsilon: float = 1e-4,
        max_iter: int = 1000
    ) -> Optional[int]:
        """
        Computes approximate mixing time for an undirected, unweighted graph using
        a sparse random-walk transition matrix.

        Parameters
        ----------
        edges : np.ndarray
            Array of shape (m, 2) or (m, 3) containing [node1, node2] or
            [node1, node2, length] for each edge (length is ignored)
        n_nodes : int
            Number of nodes in the graph
        epsilon : float, optional
            Convergence threshold for total variation distance (default: 1e-4)
        max_iter : int, optional
            Maximum number of iterations (default: 1000)

        Returns
        -------
        Optional[int]
            Number of steps until mixing, or None if not converged
        """
        # Build sparse adjacency structure with unit weights
        row, col, data = [], [], []
        deg = np.zeros(n_nodes, dtype=np.float64)

        for edge in edges:
            u, v = int(edge[0]), int(edge[1])

            # Add both directions for undirected graph
            row.extend([u, v])
            col.extend([v, u])
            data.extend([1.0, 1.0])
            deg[u] += 1
            deg[v] += 1

        # Create sparse matrices and compute transition probabilities
        adjacency_sparse = sp.coo_matrix((data, (row, col)), shape=(n_nodes, n_nodes))
        adjacency_csr = adjacency_sparse.tocsr()
        inv_deg = np.zeros(n_nodes, dtype=np.float64)
        inv_deg[deg > 0] = 1.0 / deg[deg > 0]

        # Compute stationary distribution
        total_degree = deg.sum()
        pi = deg / total_degree

        # Power iteration
        p = np.ones(n_nodes) / n_nodes
        for t in range(max_iter):
            p_next = np.zeros(n_nodes, dtype=np.float64)

            for i in range(n_nodes):
                if deg[i] > 0:
                    start, end = adjacency_csr.indptr[i:i+2]
                    for idx in range(start, end):
                        j = adjacency_csr.indices[idx]
                        p_next[j] += p[i] / deg[i]

            p = p_next

            if 0.5 * np.sum(np.abs(p - pi)) < epsilon:
                return t + 1

        return None
