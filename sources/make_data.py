
import json
tools=[
 {"name":"give_item","description":"Give an item to the player","parameters":{"type":"object","properties":{"item":{"type":"string"},"quantity":{"type":"integer"}},"required":["item","quantity"]}},
 {"name":"set_weather","description":"Set the game weather. One of: sunny, rain, snow.","parameters":{"type":"object","properties":{"weather":{"type":"string","enum":["sunny","rain","snow"]}},"required":["weather"]}},
 {"name":"spawn_enemy","description":"Spawn enemies near the player","parameters":{"type":"object","properties":{"enemy":{"type":"string"},"count":{"type":"integer"}},"required":["enemy","count"]}},
 {"name":"teleport_player","description":"Teleport the player to map coordinates","parameters":{"type":"object","properties":{"x":{"type":"integer"},"y":{"type":"integer"}},"required":["x","y"]}},
]
rows=[]
def add(q, ans): rows.append({"query":q,"tools":tools,"answers":ans,"reasoning":"args from query spans"})
items=["health potion","iron sword","wooden shield","bread","magic amulet"]
for i,it in enumerate(items):
    add(f"Give the player {i+1} {it}.", [{"name":"give_item","arguments":{"item":it,"quantity":i+1}}])
    add(f"Hand over a {it} to the player, quantity {i+2}.", [{"name":"give_item","arguments":{"item":it,"quantity":i+2}}])
for w in ["sunny","rain","snow"]:
    add(f"Make it {w}.", [{"name":"set_weather","arguments":{"weather":w}}])
    add(f"Set the weather to {w} please.", [{"name":"set_weather","arguments":{"weather":w}}])
for e,c in [("goblin",2),("skeleton",5),("wolf",3),("orc",4)]:
    add(f"Spawn {c} {e}s near the player.", [{"name":"spawn_enemy","arguments":{"enemy":e+"s","count":c}}])
add("Teleport the player to 10, 20.", [{"name":"teleport_player","arguments":{"x":10,"y":20}}])
add("Move the player to coordinates x=33, y=7.", [{"name":"teleport_player","arguments":{"x":33,"y":7}}])
add("Give the player 1 bread and set the weather to sunny.", [{"name":"give_item","arguments":{"item":"bread","quantity":1}},{"name":"set_weather","arguments":{"weather":"sunny"}}])
add("What is the capital of France?", [])
add("Nice day today.", [])
add("Tell me a joke.", [])
add("My name is Kael and I am a knight.", [])
add("Do not spawn anything. Set the weather to rain.", [{"name":"set_weather","arguments":{"weather":"rain"}}])
with open("/tmp/bottest/needle_train.jsonl","w") as f:
    for r in rows: f.write(json.dumps(r)+"\n")
print("rows:",len(rows))
