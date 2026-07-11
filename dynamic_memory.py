"""
Dynamic memory backbone skeleton.

The memory backbone is shared by the temporal and spatial streams.
It stores node states and last update timestamps in chronological order.
"""


class DynamicMemoryBackbone:
    def __init__(self, num_nodes, memory_dimension):
        self.memory = initialize_node_memory(num_nodes, memory_dimension)
        self.last_update = initialize_last_update_time(num_nodes)
        self.previous_update = initialize_last_update_time(num_nodes)

    def reset(self):
        """Reset memory before a new chronological pass."""
        self.memory = reset_to_initial_memory()
        self.last_update = reset_last_update_time()
        self.previous_update = reset_last_update_time()

    def read(self, node_ids):
        """Return current memory states for selected nodes."""
        return self.memory[node_ids]

    def last_update_time(self, node_ids):
        return self.last_update[node_ids]

    def previous_update_time(self, node_ids):
        return self.previous_update[node_ids]

    def update(self, src, dst, t, messages):
        """
        Update memory for source and destination nodes.

        1. Aggregate incoming messages per node.
        2. Apply recurrent memory update.
        3. Write updated memory states.
        4. Update node timestamps.
        """
        nodes = unique_nodes(src, dst)
        aggregated_messages = aggregate_messages_by_node(nodes, messages)

        old_memory = self.read(nodes)
        new_memory = recurrent_update(old_memory, aggregated_messages)

        self.previous_update[nodes] = self.last_update[nodes]
        self.memory[nodes] = new_memory
        self.last_update[nodes] = t_for_each_node(nodes, src, dst, t)


def initialize_node_memory(num_nodes, memory_dimension):
    raise NotImplementedError


def initialize_last_update_time(num_nodes):
    raise NotImplementedError


def reset_to_initial_memory():
    raise NotImplementedError


def reset_last_update_time():
    raise NotImplementedError


def unique_nodes(src, dst):
    raise NotImplementedError


def aggregate_messages_by_node(nodes, messages):
    raise NotImplementedError


def recurrent_update(old_memory, aggregated_messages):
    """Abstract recurrent updater, e.g., GRU-style state transition."""
    raise NotImplementedError


def t_for_each_node(nodes, src, dst, t):
    raise NotImplementedError
