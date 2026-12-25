"""setup2.py recipe.json out.json: the bracket held at its two top eyes instead, with four load cases."""
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
n = r["nodes"]; body = {"link": "space.body"}
for k in [k for k, v in n.items() if v["type"] in ("sim.load", "sim.fixed", "sim.load_case")]: del n[k]
top, left, right, legs, legl, legr = "2, 4, 26, 28", "5, 25", "3, 27", "0, 1, 29, 30", "0, 30", "1, 29"
n["held"] = {"type": "sim.fixed", "inputs": {"cad": body, "faces": top}}; last = "held"
def load(name, faces, amount, vector):
    global last
    n[name] = {"type": "sim.load", "inputs": {"cad": body, "faces": faces, "kind": "force", "amount": amount, "direction": "custom", "vector": vector, "add_to": {"link": last + ".conditions"}}}; last = name
def case(name):
    global last
    n["case_" + name] = {"type": "sim.load_case", "inputs": {"loads": {"link": last + ".conditions"}, "name": name}}; last = "case_" + name
load("push_x", legs, 150, "1, 0, 0"); case("push along")
load("push_y", legs, 100, "0, 1, 0"); case("push across")
load("pull_l", left, 200, "0.3, -0.4, -0.87"); case("pull left")
load("down_r", right, 150, "0, 0, -1"); load("down_leg", legl, 150, "0, 0.3, -1"); case("weight")
t = n["topology_1"]["inputs"]; t["conditions"] = {"link": last + ".conditions"}
json.dump(r, open(sys.argv[2], "w"), indent=1)
