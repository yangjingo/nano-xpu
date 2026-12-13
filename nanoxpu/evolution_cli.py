"""Repository evolution CLI. Stage/plan/verify are offline; rollout/recover are explicit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from nanoxpu.repository_snapshot import stage_repository
from nanoxpu.repository_impact import repository_impact
from nanoxpu.repository_candidate import verify_candidate


def external_verifier(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError("trusted verifier script is missing")

    def verify(controller, infos):
        payload = {"plan": controller.plan.public_dict(), "workers": list(infos)}
        result = subprocess.run([sys.executable, str(path)], input=json.dumps(payload), text=True,
                                capture_output=True, timeout=controller.plan.profile.timeouts.request_seconds)
        if result.returncode:
            return False
        try:
            return json.loads(result.stdout) == {"accepted": True}
        except ValueError:
            return False
    return verify


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nano-xpu evolve")
    commands = parser.add_subparsers(dest="action", required=True)
    stage = commands.add_parser("stage", help="Materialize an exact reviewed Git revision")
    stage.add_argument("repository")
    stage.add_argument("revision")
    stage.add_argument("--store", required=True)
    plan = commands.add_parser("plan", help="Analyze two repository snapshots")
    plan.add_argument("base")
    plan.add_argument("candidate")
    verify = commands.add_parser("verify", help="Run CPU gates in disposable copies")
    verify.add_argument("candidate")
    verify.add_argument("--baseline", required=True)
    verify.add_argument("--receipt", required=True)
    verify.add_argument("--timeout", type=int, default=300)
    campaign = commands.add_parser("campaign", help="Compare CPU trials or run a bounded correctness loop")
    campaign.add_argument("model")
    campaign.add_argument("--reference", required=True)
    campaign.add_argument("--output", required=True)
    campaign.add_argument("--provider", action="append", default=[], help="Trusted candidate file or package, repeatable")
    campaign.add_argument("--proposer", help="Trusted Python script: JSON feedback on stdin, CPU GQA source on stdout")
    campaign.add_argument("--rounds", type=int, help="Proposal budget (1..16); stop at first cold-verified edit")
    campaign.add_argument("--atom", default="cpu_gqa", help="Worker logic slot for the candidate implementations")
    campaign.add_argument("--repeats", type=int, default=3)
    campaign.add_argument("--max-seqs", type=int, default=2)
    campaign.add_argument("--chunk", type=int, default=128)
    trial = commands.add_parser("verify-trial", help="Cold-start a recorded trial and compare independent greedy IDs")
    trial.add_argument("record")
    trial.add_argument("--model", required=True)
    trial.add_argument("--reference", required=True)
    trial.add_argument("--receipt", required=True)
    dist = commands.add_parser("distribute", help="Prepare verified repository checkout on deployment nodes")
    dist.add_argument("repository")
    dist.add_argument("--snapshot", required=True)
    dist.add_argument("--receipt", required=True)
    dist.add_argument("-f", "--file", required=True)
    rollout = commands.add_parser("rollout", help="Stop recorded deployment and activate prepared candidate checkout")
    rollout.add_argument("--name", required=True)
    rollout.add_argument("-f", "--file", required=True)
    rollout.add_argument("--snapshot", required=True)
    rollout.add_argument("--receipt", required=True)
    rollout.add_argument("--verifier", required=True)
    rollout.add_argument("--baseline-verifier", required=True)
    rollout.add_argument("--state-dir")
    recover = commands.add_parser("recover", help="Restart the durable repository decision")
    recover.add_argument("--name", required=True)
    recover.add_argument("--verifier", required=True)
    recover.add_argument("--state-dir")
    args = parser.parse_args(argv)
    try:
        if args.action == "stage":
            result = {"snapshot_path": str(stage_repository(args.repository, args.revision, args.store))}
        elif args.action == "plan":
            result = repository_impact(args.base, args.candidate)
        elif args.action == "campaign":
            from nanoxpu.campaign import run_campaign
            result = run_campaign(args.model, args.reference, args.output, repeats=args.repeats,
                                  max_seqs=args.max_seqs, chunk=args.chunk, providers=args.provider, atom=args.atom,
                                  proposer=args.proposer, rounds=args.rounds)
        elif args.action == "verify-trial":
            from nanoxpu.trial import verify_trial
            result = verify_trial(args.record, args.model, args.reference, args.receipt)
        elif args.action == "verify":
            result = verify_candidate(args.candidate, args.receipt, baseline=args.baseline, timeout=args.timeout)
        elif args.action == "distribute":
            from nanoxpu.deployment.planner import plan_file
            from nanoxpu.deployment.ssh import SSHExecutor
            from nanoxpu.deployment.node_snapshot import distribute
            from nanoxpu.repository_candidate import read_receipt
            read_receipt(args.snapshot, args.receipt)
            deployment = plan_file(args.file)
            result = distribute(args.repository, args.snapshot, deployment, SSHExecutor(deployment.profile))
        else:
            from nanoxpu.deployment.controller import Controller
            from nanoxpu.deployment.evolution import RepositoryEvolution
            from nanoxpu.deployment.planner import plan_file
            base = Controller.load(args.name, root=args.state_dir)
            try:
                evolution = RepositoryEvolution(base)
                accept = external_verifier(args.verifier)
                if args.action == "rollout":
                    candidate = Controller(plan_file(args.file), root=args.state_dir)
                    try:
                        result = evolution.rollout(candidate, args.snapshot, args.receipt,
                                                   verify=accept, verify_base=external_verifier(args.baseline_verifier))
                    finally:
                        candidate.close()
                else:
                    result = evolution.recover(controller_factory=lambda record: Controller.from_record(
                        record, root=args.state_dir), verify=accept)
            finally:
                base.close()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"evolution failed: {exc}\n")
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
