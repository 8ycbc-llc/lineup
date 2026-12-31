"""Check the public repository's runner and event boundaries."""
from pathlib import Path
import unittest

from lineup.schema import load_yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


class WorkflowIsolationTests(unittest.TestCase):
    def test_only_dedicated_runners(self):
        for path in WORKFLOWS.glob("*.y*ml"):
            for name, job in load_yaml(path)["jobs"].items():
                with self.subTest(workflow=path.name, job=name):
                    if "uses" in job:
                        self.assertEqual(job["uses"], "./.github/workflows/pages.yml")
                    else:
                        self.assertEqual(job["runs-on"], "lineup-ci-arc")

    def test_ci_trust_boundary(self):
        ci = load_yaml(WORKFLOWS / "ci.yml")
        self.assertEqual(set(ci["on"]), {"pull_request", "push", "workflow_dispatch"})
        for event in ("pull_request", "push"):
            self.assertEqual(ci["on"][event]["branches"], ["master", "accepted"])
        self.assertEqual(ci["permissions"], {"contents": "read"})
        job = ci["jobs"]["validate-and-test"]
        self.assertNotIn("permissions", job)
        self.assertFalse(job["steps"][0]["with"]["persist-credentials"])
        self.assertEqual(" ".join(job["if"].split()), (
            "github.repository == '8ycbc-llc/lineup' && "
            "((github.event_name == 'pull_request' && "
            "github.event.pull_request.head.repo.full_name == github.repository && "
            "(github.base_ref == 'master' || "
            "(github.base_ref == 'accepted' && github.head_ref == 'master'))) || "
            "((github.event_name == 'push' || github.event_name == 'workflow_dispatch') && "
            "(github.ref == 'refs/heads/master' || github.ref == 'refs/heads/accepted')))"
        ))

    def test_privileged_workflows_exclude_pull_requests(self):
        pages = load_yaml(WORKFLOWS / "pages.yml")
        update = load_yaml(WORKFLOWS / "update-lineup.yml")
        self.assertEqual(set(update["on"]), {"workflow_dispatch", "repository_dispatch", "schedule"})
        self.assertEqual(set(pages["on"]), {"workflow_dispatch", "workflow_call", "push", "workflow_run"})
        self.assertEqual(pages["on"]["push"]["branches"], ["master"])
        deploy = pages["jobs"]["deploy"]
        self.assertEqual(deploy["environment"]["name"], "github-pages")
        self.assertIn("github.event.workflow_run.head_repository.full_name == github.repository", deploy["if"])
        self.assertIn("github.event.workflow_run.conclusion == 'success'", deploy["if"])
        self.assertEqual(deploy["steps"][0]["with"]["ref"], "master")
