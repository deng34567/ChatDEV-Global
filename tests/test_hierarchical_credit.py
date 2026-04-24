import sys
import unittest
import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MODULE_PATH = REPO_ROOT / "inference" / "policy" / "hierarchical_credit.py"
SPEC = importlib.util.spec_from_file_location("hierarchical_credit", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)
SchedulerHierarchicalCredit = MODULE.SchedulerHierarchicalCredit


def _state_snapshot(recent_answers=None, reasoning_results=None, tool_results=None):
    return {
        "state": {
            "recent_answers": recent_answers or [],
            "reasoning_results": reasoning_results or [],
            "tool_results": tool_results or [],
        }
    }


class SchedulerHierarchicalCreditTests(unittest.TestCase):
    def test_successful_new_information_gets_progress_credit(self):
        credit = SchedulerHierarchicalCredit(
            {
                "enabled": True,
                "progress_bonus": 0.1,
                "stagnation_penalty": 0.2,
                "cost_scale": 1.0,
                "export_transition_log": False,
            },
            gamma=1.0,
        )
        trajectory = [
            {
                "reward": -0.3,
                "selected_agent": "TavilyAgent",
                "candidate_agents": ["TavilyAgent"],
                "selected_confidence": 0.8,
                "scheduler_state": _state_snapshot(tool_results=[]),
                "execution_outcome": {
                    "action_name": "search_tavily",
                    "action_parameter": "moon distance",
                    "success": True,
                },
                "next_scheduler_state": _state_snapshot(tool_results=["Successful Action: search_tavily\nResult: moon distance found"]),
            }
        ]

        result = credit.annotate_trajectory(trajectory)
        record = result["records"][0]
        self.assertTrue(record["credit"]["progress_flag"])
        self.assertFalse(record["credit"]["stagnation_flag"])
        self.assertGreater(record["credit"]["step_reward"], -0.3)

    def test_duplicate_action_without_new_information_is_stagnation(self):
        credit = SchedulerHierarchicalCredit(
            {
                "enabled": True,
                "progress_bonus": 0.1,
                "stagnation_penalty": 0.2,
                "cost_scale": 1.0,
                "export_transition_log": False,
            },
            gamma=1.0,
        )
        trajectory = [
            {
                "reward": -0.2,
                "selected_agent": "TavilyAgent",
                "candidate_agents": ["TavilyAgent"],
                "selected_confidence": 0.7,
                "scheduler_state": _state_snapshot(tool_results=[]),
                "execution_outcome": {
                    "action_name": "search_tavily",
                    "action_parameter": "same query",
                    "success": True,
                },
                "next_scheduler_state": _state_snapshot(tool_results=["Successful Action: search_tavily\nResult: first result"]),
            },
            {
                "reward": -0.2,
                "selected_agent": "TavilyAgent",
                "candidate_agents": ["TavilyAgent"],
                "selected_confidence": 0.6,
                "scheduler_state": _state_snapshot(tool_results=["Successful Action: search_tavily\nResult: first result"]),
                "execution_outcome": {
                    "action_name": "search_tavily",
                    "action_parameter": "same query",
                    "success": True,
                },
                "next_scheduler_state": _state_snapshot(tool_results=["Successful Action: search_tavily\nResult: first result"]),
            },
        ]

        result = credit.annotate_trajectory(trajectory)
        record = result["records"][1]
        self.assertTrue(record["credit"]["stagnation_flag"])
        self.assertEqual(record["credit"]["failure_type"], "duplicate_action")


if __name__ == "__main__":
    unittest.main()
