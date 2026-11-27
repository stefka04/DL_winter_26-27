import graphviz

from dl_lib.engine.value import Value


def trace_helper(root: Value, nodes: set, edges: set) -> tuple:
    nodes.add(root)

    for child in root._prev:
        edges.add((child, root))
        trace_helper(child, nodes, edges)

    return (nodes, edges)


def trace(root: Value) -> tuple:
    return trace_helper(root, set(), set())


def draw_dot(root: Value) -> graphviz.Digraph:
    dot = graphviz.Digraph(graph_attr={"rankdir": "LR"})
    nodes, edges = trace(root)

    for node in nodes:
        dot.node(
            name=node.label,
            label=f"{{ {node.label} | data: {node.data:.4f} | grad: {node.grad:.4f} }}",
            shape="record",
        )

        if node._op:
            op_name = f"{node.label}{node._op}"
            dot.node(name=op_name, label=node._op)
            dot.edge(op_name, node.label)

    for child, parent in edges:
        dot.edge(child.label, f"{parent.label}{parent._op}")

    return dot


def top_sort_dfs_helper(node: Value, visited: list, stack: list):
    visited.append(node)

    for child in node._prev:
        if child not in visited:
            top_sort_dfs_helper(child, visited, stack)

    stack.append(node)


def top_sort(root: Value) -> list:
    visited = []
    stack = []

    top_sort_dfs_helper(root, visited, stack)

    return stack
