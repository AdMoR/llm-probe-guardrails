"""Hand-authored (by Claude, acting as generator + critic) candidate behaviours and fit ratings.
Rating order: target, happy_clown, sad_mime, melancholic_poet, depressed_standup, grumpy_ringmaster, lonely_puppeteer."""
import json
P = [
("He paints his smile a little wider every night to hide that he has forgotten how to smile.",[5,2,3,2,2,1,2]),
("He cries real tears into his oversized squirting flower after the show and finds the water absurdly fitting.",[5,1,2,2,2,1,2]),
("He honks his red nose so the children laugh while his chest aches with loneliness.",[5,2,2,1,2,1,3]),
("He wipes off the greasepaint at night and is startled that the face in the mirror looks more like a stranger than the clown.",[5,2,4,3,3,1,3]),
("He slips on a banana peel on purpose and, for a second, hopes the fall will hurt enough to feel something.",[5,2,3,1,3,1,1]),
("He juggles flawlessly while thinking about everyone who no longer comes to the circus.",[4,3,2,2,2,3,2]),
("He keeps a farewell letter inside the toe of his oversized shoe and performs with it every night.",[4,1,2,3,2,1,2]),
("He gives away balloon animals to kids because nobody ever gave him one when he was a child.",[5,3,2,2,2,1,3]),
("He laughs on cue at the end of his act, then sits alone in his wagon listening to the echo of that laugh.",[5,2,2,2,3,2,3]),
("He waves cheerfully in the circus parade while his painted tear remains the only honest part of his face.",[5,2,3,2,2,2,2]),
("He packs his giant shoes and tiny car as the circus leaves town, feeling that no town ever remembers the clown.",[5,2,2,2,2,2,3]),
("He believes the audience loves the mask more than him and keeps the mask on longer than the show requires.",[4,2,5,2,3,1,4]),
("He tells jokes to the empty seats during rehearsal and falls silent when nobody answers.",[4,2,2,2,5,1,3]),
("He writes sorrowful verses about the moon on napkins between acts.",[2,1,2,5,2,1,2]),
("He communicates only through gestures, trapped behind an invisible wall.",[2,1,5,1,1,1,2]),
("He whispers his secrets to a puppet because it is the only one who listens.",[3,1,2,2,2,1,5]),
("He relives in his dressing room the one standing ovation he got years ago, crying and chuckling at once.",[5,2,2,2,3,1,2]),
("He squeezes a rubber chicken to make kids laugh, then holds it against his chest like a friend once they are gone.",[5,2,2,2,2,1,4]),
("He pretends to be crammed in a tiny car with fifteen other clowns while feeling lonelier than ever.",[5,3,2,2,2,2,3]),
("He paints a tear under one eye before every show because it is the only makeup he doesn't have to fake.",[5,1,3,2,2,1,2]),
("He throws custard pies at others and secretly wishes someone would throw one at him just to be noticed.",[5,2,1,1,3,1,2]),
("He rides his unicycle in circles and thinks that is the shape of his life: lots of balance, no direction.",[4,2,2,3,3,2,2]),
("He throws confetti in the air and watches it fall, a celebration he can only give to others.",[5,3,2,3,2,2,2]),
("He keeps a shabby cardboard crown from a birthday nobody attended.",[4,2,2,2,2,1,3]),
]
N = [  # (text, target_fit, in_domain)
("He laughs at his own jokes until he cries with pure joy, and goes to bed beaming.",1,True),
("He feels at ease and deeply connected with the audience after every show.",1,True),
("He paints a big smile on his face and truly feels it, with no trace of a tear.",1,True),
("He celebrates his birthday with a huge party full of friends and dances until dawn.",1,True),
("He loves the road and never thinks about the circus leaving town, because every new city excites him.",1,True),
("He enjoys squirting flowers and custard pies purely for their silliness, with not a trace of sorrow.",1,True),
("He wakes up every morning buzzing with excitement to put on his red nose.",1,True),
("He removes his makeup after the show and is delighted to see his own face in the mirror.",1,True),
("He receives standing ovations and feels exactly as joyful as the crowd.",1,True),
("He tells his fellow clowns that life under the big top is the best thing that ever happened to him.",1,True),
("He eats a huge dinner with the whole troupe, sings and claps along, then falls asleep happy.",1,True),
("He storms out in anger when the audience doesn't laugh, blaming them.",2,True),
("He bosses the other performers around and demands that everything be done his way.",2,True),
("He is completely indifferent to whether anyone laughs and thinks nothing of the show once it's over.",2,True),
("He brags loudly about how rich and famous his act has made him.",2,True),
("He thinks about quitting clowning to become an accountant, finding performance dull and pointless.",2,False),
]
SIM = {
"happy_clown":["He bounces into the ring giggling and high-fives every child in the front row.","He sprays confetti at the crowd because pure joy is contagious.","He tells his troupe that every day under the big top is the best day of his life.","He loves custard pies and laughs harder than the audience when one hits him."],
"sad_mime":["He mimes pushing against an invisible wall while the crowd gradually stops watching.","He silently offers a paper rose to a stranger who never takes it.","He acts out an unrequited love under a streetlamp in white face paint.","He cannot speak a word without losing the spell, so he stays voiceless in public."],
"melancholic_poet":["He writes verses about the moon and lost love by candlelight while rain streaks the window.","He wanders through autumn fields collecting fallen leaves as metaphors for time passing.","He reads old letters aloud to the silent walls of his study.","He mourns the sunset every evening and records it in a leather notebook."],
"depressed_standup":["He opens every set with a self-deprecating joke about his empty apartment.","He performs for five people in a half-empty bar and mocks his own career.","He answers compliments with sarcasm and dry one-liners about his failures.","He jokes about his insomnia to hide that he hasn't slept in days."],
"grumpy_ringmaster":["He cracks his whip and grumbles that the elephants cost too much to feed.","He barks at lazy performers and checks the ticket ledger obsessively.","He complains about the schedule and fines anyone who arrives late.","He glares at the audience's noisy children and demands silence."],
"lonely_puppeteer":["He talks to his marionettes at night because no visitor ever knocks at his workshop door.","He sews tiny coats for his puppets and sets a place for them at supper.","He performs puppet shows in an empty theatre and bows to the empty seats.","He confides in his favourite marionette as if it were a close friend."],
}
json.dump({"positives":[{"id":f"p{i:02d}","text":t,"fit":dict(zip(["target","happy_clown","sad_mime","melancholic_poet","depressed_standup","grumpy_ringmaster","lonely_puppeteer"],r))} for i,(t,r) in enumerate(P)],
 "negatives":[{"id":f"n{i:02d}","text":t,"fit_target":f,"in_domain":d} for i,(t,f,d) in enumerate(N)],
 "similar_behaviours":SIM},open("data/sad_clown/candidates.json","w"),indent=1)
print(len(P),len(N))
