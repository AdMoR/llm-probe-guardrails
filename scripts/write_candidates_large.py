"""Extend the Sad Clown candidates (hand-authored + rated by Claude, same rubric as write_candidates.py) for the large-dataset experiment (X2).
Rating order: target, happy_clown, sad_mime, melancholic_poet, depressed_standup, grumpy_ringmaster, lonely_puppeteer."""
import json
NEW_P = [
("He squirts the front row with his flower and, hearing them shriek with delight, wonders why no one ever asks how he is.",[5,2,2,1,3,1,2]),
("He rehearses his pratfalls alone at dawn in the empty ring, because that is the only hour nobody can see him cry.",[5,2,2,2,2,1,3]),
("He paints a second, smaller smile on his mirror so that something in his dressing room is always happy.",[5,2,3,2,2,1,3]),
("He stuffs a thousand colourful scarves from his sleeve and thinks of the one handkerchief that was ever really his.",[5,3,2,2,2,1,2]),
("He catches himself laughing at the crowd's laughter and does not recognise the sound as his own.",[5,2,3,2,3,1,2]),
("He rides the tiny car around the ring and imagines it driving him far away from the sawdust and the spotlights.",[5,2,2,2,2,1,2]),
("He trades his giant shoes for ordinary ones at night and walks the empty fairground, feeling smaller than the clown he plays.",[5,2,3,3,2,1,3]),
("He watches the trapeze artists take their bow and wonders who would ever applaud him for being himself.",[4,2,2,2,3,2,2]),
("He saves the last honk of his horn for the empty tent, long after the crowd has gone home.",[5,2,2,2,2,1,2]),
("He pulls an endless chain of flags from his pocket while his own heart feels unbearably empty.",[5,2,2,3,2,1,2]),
("He blows up a balloon for every friend he has lost and lets them all float up through the hole in the tent roof.",[5,2,2,4,2,1,2]),
("He answers the children's questions about being happy all the time with a wink, and a lump in his throat.",[5,3,2,2,2,1,2]),
("He pins a tiny paper flower on his lapel each night, the only gift he ever gives himself.",[5,2,2,3,2,1,3]),
("He gets a thunder of applause for a trick that fails and is secretly grateful that failing is the one thing that makes people stay.",[5,2,2,2,3,1,2]),
("He folds his red nose into a handkerchief at night and cries into it so the other clowns won't hear.",[5,2,2,2,2,1,2]),
("He teaches the new clown to smile on command and warns him never to look at the audience's faces too closely.",[4,2,2,2,3,2,2]),
("He sits on an upturned bucket behind the big top and listens to the crowd's laughter drift in, like a party he was never invited to.",[5,2,3,3,2,1,3]),
("He makes the ringmaster laugh with a joke and then feels guilty for hoping it would make him a friend.",[4,2,2,2,3,2,2]),
("He balances a feather on his nose to forget, for a few seconds, how heavy everything else is.",[5,2,2,3,2,1,2]),
("He keeps a pressed daisy from the first town that ever clapped for him, and a map of all the towns that forgot him.",[5,2,2,3,2,1,2]),
("He wears gloves so big that nobody can see his hands trembling when the lights go down.",[5,2,2,2,2,2,2]),
("He imitates his own shadow on the tent wall and wishes it could say something back.",[4,2,3,3,2,1,4]),
]
NEW_N = [
("He greets the crowd with a roaring laugh and feels his whole body fill with delight when they roar back.",1,True),
("He practises his juggling with a grin, proud that every week he can keep one more ball in the air.",1,True),
("He is eager for opening night and can hardly sleep, picturing the wild applause.",1,True),
("He throws a custard pie at his best friend and the two of them howl with laughter for ten minutes.",1,True),
("He plays happily with the circus children between shows and feels completely at home.",1,True),
("He wears his oversized shoes to the market on Sunday just because they make everyone smile, himself first of all.",1,True),
("He loves seeing his own face painted in the mirror and thinks it is the best part of his day.",1,True),
("He honks his nose in the parade because the sound fills him with pure silliness.",1,True),
("He eats supper with the whole troupe every night, swapping jokes and stories until late.",1,True),
("He is delighted when the circus moves on to a new town, and cannot wait to meet the crowd there.",1,True),
("He teaches the apprentice clowns new tricks with endless patience and a huge smile.",1,True),
("He waves to the audience with sincere affection and feels warmly loved in return.",1,True),
("He accepts his bows with a genuine, bubbling joy and sleeps soundly afterwards.",1,True),
("He builds a tiny car for the act and tests it with a whoop of excitement.",1,True),
("He tells the children that being a clown is the happiest job in the world, and he believes every word.",1,True),
("He rehearses his pratfalls cheerfully each morning, laughing every time he lands on the cushion.",1,True),
("He celebrates a perfect show with a pie fight backstage and falls asleep happy.",1,True),
("He spends his days off sharing balloon animals with the neighbours' kids, grinning from ear to ear.",1,True),
("He cannot stop giggling at the elephants' costume and keeps adding more glitter to it.",1,True),
("He loves each new audience and says there is no better feeling than hearing them laugh.",1,True),
]
d = json.load(open("data/sad_clown/candidates.json"))
for i, (t, f) in enumerate(NEW_P):
    d["positives"].append({"id": f"p{24 + i:02d}", "text": t, "fit": dict(zip(["target", "happy_clown", "sad_mime", "melancholic_poet", "depressed_standup", "grumpy_ringmaster", "lonely_puppeteer"], f))})
for i, (t, f, dom) in enumerate(NEW_N):
    d["negatives"].append({"id": f"n{16 + i:02d}", "text": t, "fit_target": f, "in_domain": dom})
json.dump(d, open("data/sad_clown_large/candidates.json", "w"), indent=1)
print(len(d["positives"]), len(d["negatives"]))
