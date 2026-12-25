"""capture.py recipe.json out.pkl ['{"port": value}']: optimize the recipe's topology node (read back when saved) and keep
what its result is made of: the state and the fields and conditions `_result` gets."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
import json, sys, time
import cloudpickle
sys.path.insert(0, str(ROOT))


class Got(Exception):
    pass


def main(path, out, extra):
    from engine.graph.core import Evaluator
    from engine.graph import nodes_fea as NF
    from engine.server import build_run_graph
    r = json.load(open(path, encoding="utf-8"))
    node = next(k for k, v in r["nodes"].items() if v["type"] == "sim.topology")
    r["nodes"][node]["inputs"].update(extra)

    def grab(key, state, body, keep_body, *a, **k):
        import inspect
        import numpy as np
        named = dict(inspect.signature(real).bind(key, state, body, keep_body, *a, **k).arguments)
        kept, lost = {}, []
        for n, v in named.items():
            if n == "state":
                v = {p: np.asarray(state[p]) for p in (state.files if hasattr(state, "files") else state)}
            try:
                kept[n] = cloudpickle.dumps(v)
            except Exception:
                lost.append(n)
        kept["inputs"] = cloudpickle.dumps({p: v for p, v in r["nodes"][node]["inputs"].items() if not isinstance(v, dict)})
        cloudpickle.dump(kept, open(out, "wb"))
        print("kept", sorted(kept), "lost", lost, flush=True)
        raise Got()
    real = NF._result
    NF._result = grab
    t = time.time()
    graph, _, _, _ = build_run_graph(r, "optimize", "final", [node], node, 1)
    last = [0.0]

    def event(e):
        if e["type"] == "message":
            print(f"[{time.time() - t:5.0f} s]", e.get("level"), e["text"][:220], flush=True)
    try:
        Evaluator(graph, log=None, on_event=event).run([node])
    except Exception as err:
        print(type(err).__name__, str(err)[:200])
    print(f"done {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
