import torch
import os
import glob
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from collections import Counter

print("🚀 Initializing large-scale line-by-line lyrical inference engine (Bulletproof version)...")

# 1. Automatically locate the best model checkpoint
checkpoint_dirs = glob.glob("./bert_results/checkpoint-*")
if not checkpoint_dirs:
    print("❌ Error: Model not found. Please check the ./bert_results/ directory")
    raise SystemExit

best_model_path = max(checkpoint_dirs, key=os.path.getctime)
print(f"✅ Successfully loaded model: {best_model_path}")

tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
model = DistilBertForSequenceClassification.from_pretrained(best_model_path)
model.eval()

# 2. Use the raw text directly, without any special characters
raw_lyrics_data = """
01. Believer First things first I say all the words inside my head. I'm fired up and tired of the way that things have been. Don't you tell me what you think that I can be. I'm the one at the sail I'm the master of my sea. I was broken from a young age taking my sulking to the masses. Singing from heartache from the pain. Taking my message from the veins speaking my lesson from the brain. Seeing the beauty through the pain. You break me down you build me up. Oh let the bullets fly oh let them rain. My life my love my drive it came from pain. By the grace of the fire and the flames you're the face of the future the blood in my veins.
02. Thunder Just a young gun with a quick fuse. I was uptight wanna let loose. I was dreaming of bigger things and wanna leave my old life behind. Not a yessir not a follower. Fit the box fit the mold. I was lightning before the thunder. Kids were laughing in my classes while I was scheming for the masses. Dreaming about being a big star. They say you're basic they say you're easy. Now I'm smiling from the stage while you were clapping in the nose bleeds.
03. Radioactive I'm waking up to ash and dust. I wipe my brow and I sweat my rust. I'm breathing in the chemicals. I'm breaking in shaping up then checking out on the prison bus. This is it the apocalypse. I feel it in my bones enough to make my system blow. Welcome to the new age. I raise my flags dye my clothes. It's a revolution I suppose. We'll paint it red to fit right in. All systems go the sun hasn't died deep in my bones straight from inside.
04. Demons When the days are cold and the cards all fold and the saints we see are all made of gold. When your dreams all fail and the ones we hail are the worst of all and the blood's run stale. I wanna hide the truth I wanna shelter you but with the beast inside there's nowhere we can hide. No matter what we breed we still are made of greed. This is my kingdom come. Look into my eyes it's where my demons hide. Don't get too close it's dark inside. They say it's what you make I say it's up to fate. It's woven in my soul I need to let you go.
05. Natural Will you hold the line when every one of them is giving up or giving in. In this house of mine nothing ever comes without a consequence or cost. That's the price you pay leave behind your heart and cast away. Just another product of today rather be the hunter than the prey. Standing on the edge face up because you're a natural. A beating heart of stone you gotta be so cold to make it in this world. Living your life cutthroat. Deep inside me I'm fading to black. Took an oath by the blood of my hand won't break it.
06. Whatever It Takes Falling too fast to prepare for this. Tripping in the world could be dangerous. Everybody circling it's vulturous. Negative cannibal and contrary. I'm just a symbol of those who can stay at it. Over the top and I'm ready for anything. Always a passion before the terrible always a master before the miracle. I do whatever it takes because I love how it feels when I break the chains. Always had a fear of being typical. Looking at my body feeling miserable. Looking at my years as a criminal. Ever since a ten I was pivotal. Hypocritical egotistical.
07. Enemy I wake up and I feel the air I feel the enemy. I'm searching for a reason to believe. Everybody wants to be my enemy. Spare the sympathy everybody wants to be my enemy. Look out for yourself.
08. Bad Liar Oh hush my dear it's been a difficult year. And terror's in my mind. I'm a bad liar. Now you know that I'm a bad liar. I can't be what you want me to be. I believe in making up for the things that I've done. Please believe me I'm a bad liar.
09. Bones Gimme some time to think. I'm in the bathroom looking at me. Face in the mirror is all I need. Wait until the reaper takes my life. Never gonna get me out alive. I will live a thousand million lives. My patience is waning. I got this feeling where I'm losing all control because there's magic in my bones. Go ahead and throw your stones. Playing with a stick of dynamite. Feeling like a boulder hurtling. Seeing all the vultures circling. Burning in the flames I'm working in. Look in the mirror of my mind turning the pages of my life. Drown out the voices in the air leaving the ones that never cared.
10. On Top of the World If you love somebody better tell them why they're here because they just may run away from you. I've had the highest mountains I've had the deepest rivers. You can have it all but not until you move it. Take it in but don't look down. I'm on top of the world. Paying my dues to the dirt. Been dreaming of this since a child. I've tried to cut these corners try to take the easy way out. I kept on falling short of something. It's a long way up when you hit the ground. Get up now get up.
"""

ekman_labels = ['anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise']

print("\n" + "="*60)
print("🧠 Parsing emotions line-by-line (LINE-BY-LINE)...")
print("="*60)

# 3. Simple and forceful split: replace all newlines with spaces, then split by periods to get short sentences!
all_text_flat = raw_lyrics_data.replace('\n', ' ')
sentences = [s.strip() for s in all_text_flat.split('.') if len(s.strip()) > 5]

all_emotions = []

for sentence in sentences:
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
    pred_idx = torch.argmax(probs).item()
    confidence = torch.max(probs).item()
    predicted_emotion = ekman_labels[pred_idx]
    
    all_emotions.append(predicted_emotion)
    
    # Print the first 80 characters to prevent screen clutter
    display_text = sentence[:80] + "..." if len(sentence) > 80 else sentence
    print(f"📝 Lyric: \"{display_text}\"")
    print(f"   -> 🎯 Emotion: [{predicted_emotion.upper()}] ({confidence:.1%})\n")

print("="*60)
print(f"📊 Final emotion distribution (Total lines analyzed: {len(sentences)})")
print("="*60)

emotion_counts = Counter(all_emotions)
for emotion, count in emotion_counts.most_common():
    percentage = (count / len(sentences)) * 100
    bar = "█" * int(percentage / 5) 
    print(f"{emotion.upper():<10}: {bar} {percentage:.1f}% ({count} lines)")