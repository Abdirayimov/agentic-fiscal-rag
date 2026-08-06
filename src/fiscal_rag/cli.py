"""Command-line entry point: ``fiscal-rag <command>``.

Commands
--------
``index``    build the DB-less index from the corpus.
``quality``  run the ingestion quality gate against the golden annotations.
``query``    answer one question end-to-end (retrieve -> compute -> answer/escalate).
``tune``     grid-search retrieval thresholds on a small validation set.
``train``    train the tabular Q-learning policy on the calibrated simulator.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from fiscal_rag.config import AppConfig
from fiscal_rag.ingestion import check_quality, load_corpus
from fiscal_rag.orchestration import FiscalAgent, LawSimEnv, QTable, evaluate, train
from fiscal_rag.orchestration.simulator import CalibrationProfile
from fiscal_rag.retrieval import Retriever
from fiscal_rag.retrieval.tune import ValExample, grid_search
from fiscal_rag.storage import build_index, get_embedder, load_index


def _cmd_index(cfg: AppConfig, args: argparse.Namespace) -> None:
    embedder_name = args.embedder or cfg.storage.embedder
    chunks = load_corpus(cfg.ingest.docx_dir)
    embedder = get_embedder(embedder_name, cfg.storage.dense_dim)
    print(f"indexing {len(chunks)} chunks with embedder={embedder_name} ...")
    build_index(chunks, embedder, cfg.storage.index_dir)
    print(f"index written to {cfg.storage.index_dir}")


def _cmd_quality(cfg: AppConfig, args: argparse.Namespace) -> None:
    docx_dir, golden_dir = cfg.ingest.docx_dir, cfg.ingest.golden_dir
    ok = True
    for docx_path in sorted(Path(docx_dir).glob("*.docx")):
        golden = Path(golden_dir) / f"{docx_path.stem}.golden.json"
        if not golden.exists():
            continue
        r = check_quality(docx_path, golden)
        passed = r.passed(cfg.ingest.min_parse_accuracy)
        ok = ok and passed
        print(
            f"{r.source}: strategy={r.strategy} parsed={r.parsed}/{r.expected} "
            f"acc={r.accuracy:.3f} {'PASS' if passed else 'FAIL'}"
        )
        for issue in r.issues:
            print("   -", issue)
    raise SystemExit(0 if ok else 1)


def _cmd_query(cfg: AppConfig, args: argparse.Namespace) -> None:
    index = load_index(cfg.storage.index_dir)
    retriever = Retriever(index, cfg.retrieval)
    qtable = QTable.load(args.qtable) if args.qtable else None
    agent = FiscalAgent(retriever, cfg.agent, qtable=qtable)
    as_of = date.fromisoformat(args.as_of) if args.as_of else None
    trace = agent.answer(args.question, as_of=as_of, base_amount=args.base, formula=args.formula)
    print(json.dumps(trace.model_dump(mode="json"), ensure_ascii=False, indent=2))


def _cmd_tune(cfg: AppConfig, args: argparse.Namespace) -> None:
    index = load_index(cfg.storage.index_dir)
    validation = [
        ValExample("QQS stavkasi necha foiz", "258", date(2024, 1, 1)),
        ValExample("qo'shilgan qiymat solig'i stavkasi 2021 yilda", "258", date(2021, 1, 1)),
        ValExample("daromad solig'i stavkasi", "381", date(2024, 1, 1)),
        ValExample("ijtimoiy soliq stavkasi", "405", date(2024, 1, 1)),
        ValExample("QQS ro'yxatga olish chegarasi", "250", date(2024, 1, 1)),
    ]
    best = grid_search(index, validation, k_grid=[3, 5, 8], cutoff_grid=[0.30, 0.40, 0.45, 0.55])
    print(
        f"best: top_k={best.top_k} cutoff={best.similarity_cutoff} "
        f"recall={best.recall:.2f} ambiguity_rate={best.ambiguity_rate:.2f}"
    )


def _cmd_train(cfg: AppConfig, args: argparse.Namespace) -> None:
    profile = CalibrationProfile.target_domain() if args.target else CalibrationProfile()
    env = LawSimEnv(profile=profile, reward=cfg.agent.reward, max_steps=cfg.agent.max_steps)
    q = QTable(alpha=cfg.agent.alpha, gamma=cfg.agent.gamma, epsilon=cfg.agent.epsilon)
    returns = train(env, q, episodes=args.episodes)
    window = max(1, args.episodes // 10)
    early = sum(returns[:window]) / window
    greedy = evaluate(env, q, episodes=2000)
    print(
        f"episodes={args.episodes}  train return {early:.2f} (early, exploring) "
        f"-> greedy-eval return {greedy:.2f}"
    )
    if args.save:
        q.save(args.save)
        print(f"Q-table saved -> {args.save}  (use `query --qtable {args.save}`)")

    # A readable decision table for the first post-retrieval decision state.
    from fiscal_rag.orchestration.state import HIGH, LOW, MED, State

    labels = {LOW: "LOW ", MED: "MED ", HIGH: "HIGH"}
    print("\nlearned greedy policy (n_relevant=2, steps_left=5):")
    print("  confidence  tool_ready  ambiguous  ->  action")
    for conf in (LOW, MED, HIGH):
        for tr in (0, 1):
            for amb in (0, 1):
                s = State(confidence=conf, n_relevant=2, tool_ready=tr, ambiguous=amb, steps_left=5)
                action = q.best_action(s).value
                print(f"  {labels[conf]}        {tr}           {amb}        ->  {action}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="fiscal-rag", description=__doc__)
    parser.add_argument("--config", help="path to a YAML config (defaults if omitted)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="build the index from the corpus")
    p_index.add_argument("--embedder", choices=["hashing", "bge-m3"], default=None)
    p_index.set_defaults(func=_cmd_index)

    sub.add_parser("quality", help="run the ingestion quality gate").set_defaults(func=_cmd_quality)

    p_query = sub.add_parser("query", help="answer one question end-to-end")
    p_query.add_argument("question")
    p_query.add_argument("--as-of", help="effective date, YYYY-MM-DD")
    p_query.add_argument("--base", type=float, help="base amount for a calculation")
    p_query.add_argument("--formula", help="force a specific formula name")
    p_query.add_argument("--qtable", help="path to a Q-table JSON from `train --save`")
    p_query.set_defaults(func=_cmd_query)

    sub.add_parser("tune", help="grid-search retrieval thresholds").set_defaults(func=_cmd_tune)

    p_train = sub.add_parser("train", help="train the Q-learning policy on the simulator")
    p_train.add_argument("--episodes", type=int, default=40000)
    p_train.add_argument("--save", help="write the trained Q-table to this JSON file")
    p_train.add_argument(
        "--target", action="store_true", help="use the harder target-domain profile"
    )
    p_train.set_defaults(func=_cmd_train)

    args = parser.parse_args(argv)
    cfg = AppConfig.load(args.config)
    args.func(cfg, args)


if __name__ == "__main__":
    main()
