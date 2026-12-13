import unittest

from rap.mcts import MCTS, MCTSNode


class RewardNode(MCTSNode):
    def __init__(self, reward, children=()):
        self._reward = reward
        self._children = list(children)
        self._visited = False

    def find_children(self):
        self._visited = True
        return self._children

    def find_one_child(self):
        return self._children[0]

    @property
    def is_terminal(self):
        return not self._children

    @property
    def reward(self):
        return self._reward

    @property
    def visited(self):
        return self._visited


class MeanRewardTests(unittest.TestCase):
    def test_single_terminal_reward_is_not_halved(self):
        node = RewardNode(8)
        search = MCTS(prior=True, aggr_reward="mean")
        search.rollout(node)
        self.assertEqual(search.Q[node], 8)
        self.assertEqual(search.M[node], 8)
        self.assertEqual(search.N[node], 1)

    def test_rollout_mean_matches_terminal_path_mean(self):
        leaf = RewardNode(8)
        root = RewardNode(2, [leaf])
        search = MCTS(prior=True, aggr_reward="mean")
        search.rollout(root)
        terminal, mean = search.max_mean_terminal(root)
        self.assertIs(terminal, leaf)
        self.assertEqual(mean, 5)
        self.assertEqual(search.Q[root], mean)
        self.assertEqual(search.Q[leaf], 8)

    def test_discounted_mean_uses_only_weights_of_actual_nodes(self):
        path = [RewardNode(2), RewardNode(3), RewardNode(8)]
        search = MCTS(discount=0.5, aggr_reward="mean")
        search._back_propagate(path)
        self.assertAlmostEqual(
            search.Q[path[0]], (2 + 0.5 * 3 + 0.25 * 8) / (1 + 0.5 + 0.25)
        )
        self.assertAlmostEqual(search.Q[path[1]], (3 + 0.5 * 8) / (1 + 0.5))
        self.assertEqual(search.Q[path[2]], 8)

    def test_repeated_rollouts_accumulate_correct_means_and_visits(self):
        root = RewardNode(2)
        search = MCTS(aggr_reward="mean")
        search._back_propagate([root, RewardNode(4)])
        search._back_propagate([root, RewardNode(10)])
        self.assertEqual(search.N[root], 2)
        self.assertEqual(search.Q[root], 3 + 6)
        self.assertEqual(search.M[root], 6)

    def test_zero_discount_keeps_each_nodes_own_reward(self):
        path = [RewardNode(2), RewardNode(8)]
        search = MCTS(discount=0, aggr_reward="mean")
        search._back_propagate(path)
        self.assertEqual([search.Q[node] for node in path], [2, 8])

    def test_sum_aggregation_still_uses_the_discounted_sum(self):
        path = [RewardNode(2), RewardNode(3), RewardNode(8)]
        search = MCTS(discount=0.5, aggr_reward="sum")
        search._back_propagate(path)
        self.assertEqual([search.Q[node] for node in path], [5.5, 7, 8])


if __name__ == "__main__":
    unittest.main()
