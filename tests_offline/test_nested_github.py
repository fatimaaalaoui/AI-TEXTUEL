import unittest
from types import SimpleNamespace
from knowledge_collection.collectors.github_collector import GithubCollector


class NestedRepo(unittest.TestCase):
    def test_auto_discovery(self):
        calls = []
        class Host:
            def spec(self, cap):
                return dict(server="github", tool=cap, args={"path": "{path}"} if cap=="github_get_file" else {})
            def call(self, server, tool, args):
                calls.append(args.get("path"))
                if tool == "github_search_repos":
                    return dict(ok=True, structured={"items":[{"full_name":"org/sample"}]})
                values = {
                    "README.md": "# Sample",
                    "": [{"path":"setup.py"},{"path":"src","type":"dir"}],
                    "src": [{"type":"dir","name":"../outside"},{"type":"dir","name":"aaa"},
                            {"type":"dir","path":"src/sample"}],
                    "src/sample": [{"name":"__init__.py"},{"name":"api.py"}],
                    "src/sample/api.py": "def fetch(): return 1",
                    "examples": [], "docs": [{"name":"guide.md"}], "docs/guide.md":"# Guide"
                }
                return dict(ok=True, structured=values[args["path"]])
        docs = GithubCollector(Host()).collect(SimpleNamespace(text="sample"), {})
        self.assertEqual([d.meta["path"] for d in docs], ["README.md","src/sample/api.py","docs/guide.md"])
        self.assertLessEqual(len(calls),8)
