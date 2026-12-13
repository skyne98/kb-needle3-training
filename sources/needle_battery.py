
import cactus, time, json
@cactus.tool
def give_item(item: str, quantity: int):
    "Give an item to the player"
    return {"item": item, "quantity": quantity}
@cactus.tool
def set_weather(weather: str):
    "Set the game weather. One of: sunny, rain, snow."
    return {"weather": weather}
@cactus.tool
def spawn_enemy(enemy: str, count: int):
    "Spawn enemies near the player"
    return {"enemy": enemy, "count": count}
@cactus.tool
def teleport_player(x: int, y: int):
    "Teleport the player to map coordinates x, y"
    return {"x": x, "y": y}
tools=[give_item,set_weather,spawn_enemy,teleport_player]
cases=[
 ("single explicit","Give the player 2 health potions."),
 ("quantity in words","Give the player a couple of health potions."),
 ("distractor item","The goblin is holding an iron sword, but please give the player a wooden shield, quantity 1."),
 ("negation","Do NOT give the player any potions. Just set the weather to rain."),
 ("enum violation (hail)","Set the weather to hail."),
 ("optional missing arg","Set the weather."),
 ("unseen tool teleport","Teleport the player to coordinates x=120, y=45."),
 ("pronoun no antecedent","Give it to him."),
 ("conditional","Give the player a sword, and only if the weather is sunny, spawn 2 goblins."),
 ("triple call","Give the player 1 bread, set weather to snow, and spawn 4 skeletons."),
 ("chat/no-tool","What is the capital of France?"),
 ("statement not command","My name is Kael and I have 30 gold."),
]
for label,q in cases:
    t=time.time()
    try:
        with cactus.Cactus(tools=tools) as agent:
            r=agent.run(q)
        res=r.get("results") if isinstance(r,dict) else r
        print(f"{label}: {json.dumps(res)}  [{time.time()-t:.1f}s]", flush=True)
    except Exception as e:
        print(f"{label}: ERROR {type(e).__name__} {str(e)[:200]}", flush=True)
