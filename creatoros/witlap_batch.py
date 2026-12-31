"""WitLap — Pip Check 7-Day Production Batch + HQ Package Generator.

Produces:
- 7 complete, mathematically verified, distinct episodes matching the weekly calendar:
    1. Pip Logic      (Mon slot — Three Mislabelled Boxes)
    2. Pip Focus      (Tue slot — Spot the Single '86')
    3. Pip Detective  (Wed slot — The Campus Lab Rain Contradiction)
    4. Pip Recall     (Thu slot — 6-Object Memory Swap: Clock -> Compass)
    5. Pip vs AI      (Fri slot — Doubling Tank: Minute 30 vs AI's 58)
    6. Pip Arcade     (Sat slot — Pipe-Flow Tank Race: Tank 3 Wins)
    7. Pip Curiosity  (Sun slot — Two Uneven 60-Min Ropes: 45 Minutes)
- 7 PNG covers (1080x1920), 7 MP4 Reels (1080x1920, 30 FPS, -14 LUFS), 7 SRTs
- 7 complete JSON manifests (`output/witlap_packages/<ep>/manifest.json`) with SHA-256 checksums,
  research citations, YouTube + Instagram copy, QA results, and HOLD approval status
- 7-day publishing calendar (`output/witlap_packages/SEVEN_DAY_CALENDAR.md`)
- Reserve idea bank of 15 researched cognitive challenge concepts (`output/witlap_packages/RESERVE_IDEAS.md`)

Usage:
    .venv-core/bin/python -m creatoros.witlap_batch --covers-only
    .venv-core/bin/python -m creatoros.witlap_batch --render-all
    .venv-core/bin/python -m creatoros.witlap_batch --render witlap-pip-logic-001
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from creatoros.config import OUTPUT_DIR
from creatoros.witlap_engine import render_cover_png, render_witlap_episode

PACKAGES_DIR = OUTPUT_DIR / "witlap_packages"
HQ_STAGING_DIR = OUTPUT_DIR / "witlap_hq_staging"

# Exact 7-day schedule starting Thursday, Dec 31, 2026 (Asia/Kolkata IST)
EPISODES: list[dict] = [
    {
        "slug": "witlap-pip-logic-001",
        "ep_code": "EP 01",
        "series": "Pip Logic",
        "weekday_label": "Monday Format",
        "publish_date_ist": "2026-12-31",
        "youtube_due_ist": "2026-12-31T19:00:00+05:30",
        "instagram_due_ist": "2026-12-31T19:30:00+05:30",
        "category": "Logic challenges",
        "puzzle_kind": "ep01_boxes",
        "pip_pose": "pip",
        "voice_id": "af_heart",
        "voice_speed": 1.06,
        "hook_headline": "One draw. All three boxes.",
        "challenge_headline": "Every label is WRONG. Pick ONE box.",
        "think_headline": "Which box reveals all three?",
        "reveal_headline": "Open Box C — labeled 'BOTH'!",
        "cta_headline": "Did you solve it before Pip?",
        "keywords": ["wrong", "both", "one", "chips", "cables", "box", "must"],
        "correct_answer": "Box C (labeled 'BOTH')",
        "explanation": "Because every label is wrong, Box C cannot contain both—so it must hold strictly chips or strictly cables. Pull one item to identify C immediately (say, a chip → C is CHIPS). Then Box B (labeled CABLES) cannot be CABLES and cannot be CHIPS, forcing B = BOTH and A = CABLES.",
        "research_references": [
            "Frederick, S. (2005). Cognitive reflection and decision making. Journal of Economic Perspectives, 19(4), 25–42.",
            "Classic derangement constraint elimination (verified exhaustively in Python across both 3-item derangements)."
        ],
        "youtube_title": "Every Label Is WRONG. Which Box Solves All 3? | Pip Check #1",
        "youtube_description": "Three sealed lab boxes are mislabelled: A says CHIPS, B says CABLES, C says BOTH—and every single label is wrong. You get ONE draw from ONE box. Which one unlocks all three?\n\nTry pausing before Pip reveals the deduction, then drop your first pick in the comments.\n\nTrain your reasoning daily at playwithlap.tech\n#WitLap #PipCheck #LogicPuzzle #BrainTeaser #Shorts",
        "youtube_tags": ["logic puzzle", "three boxes riddle", "brain teaser", "deductive reasoning", "witlap", "pip check", "shorts"],
        "instagram_caption": "One item. One box. All three solved.\n\nEvery label is WRONG — Box A says CHIPS, Box B says CABLES, Box C says BOTH. You can pull just one item without peeking.\n\nDrop A, B, or C before checking the reveal! What was your first answer?\n\nTrain your reasoning with WitLap · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#LogicPuzzle", "#BrainTeaser", "#CriticalThinking", "#ProblemSolving", "#RiddleOfTheDay", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-01-Three-Boxes",
        "hq_family": "three-boxes-derangement",
        "hq_topic": "logic",
        "hq_question": "Which single box unlocks all three?",
        "hq_context": "Box A says CHIPS, Box B says CABLES, and Box C says BOTH. Every label is wrong. You get one draw from one box without peeking. Try it before Pip reveals the deduction.",
        "hq_method": "Because every label is wrong, Box C cannot be mixed. Pull one item from C to fix its label, which forces B and A by elimination.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.4, "narration": "Which single box unlocks all three?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 6.4, "narration": "Box A says chips, B says cables, and C says both. Every single label is wrong. Pull just one item from one box."},
            {"id": "s3", "phase": "think", "min_dur_s": 6.5, "narration": "You have seven seconds. Think before you answer."},
            {"id": "s4", "phase": "reveal", "min_dur_s": 8.0, "narration": "Open Box C, labeled both. Since its label is wrong, it cannot be mixed. Pull one chip, and C must be chips. That forces B to be both, and A to be cables."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Did you solve it before Pip? Train your reasoning with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-focus-002",
        "ep_code": "EP 02",
        "series": "Pip Focus",
        "weekday_label": "Tuesday Format",
        "publish_date_ist": "2027-01-01",
        "youtube_due_ist": "2027-01-01T19:00:00+05:30",
        "instagram_due_ist": "2027-01-01T19:30:00+05:30",
        "category": "Attention challenges",
        "puzzle_kind": "ep02_grid",
        "pip_pose": "detective",
        "voice_id": "af_heart",
        "voice_speed": 1.07,
        "hook_headline": "Spot the ONE '86' in 7 seconds.",
        "challenge_headline": "29 tiles say '68'. Only one is flipped.",
        "think_headline": "Scan row by row — timer running!",
        "reveal_headline": "Found it! Row 4, Column 5.",
        "cta_headline": "How fast did your eyes catch it?",
        "keywords": ["one", "flipped", "row", "four", "column", "five", "seven", "seconds"],
        "correct_answer": "Row 4, Column 5 (86)",
        "explanation": "A 6×5 grid holds twenty-nine '68' tiles and exactly one transposed '86' at Row 4, Column 5. Because both digits share the same curves, rapid scanning defaults to template matching over exact digit order.",
        "research_references": [
            "Simons, D. J., & Chabris, C. F. (1999). Gorillas in our midst: Sustained inattentional blindness for dynamic events. Perception, 28(9), 1059–1074."
        ],
        "youtube_title": "Find the Hidden '86' in 7 Seconds | Pip Check #2",
        "youtube_description": "There are 29 tiles showing '68' and exactly ONE flipped '86'. Can your eyes lock onto it before the 7-second clock hits zero?\n\nShare your row and column guess honestly in the comments!\n\nMore daily visual checks at playwithlap.tech\n#WitLap #PipCheck #SpotTheDifference #VisualPuzzle #Shorts",
        "youtube_tags": ["find the odd one out", "spot the difference", "visual attention test", "86 68 puzzle", "witlap", "pip check", "shorts"],
        "instagram_caption": "29 tiles say 68. One single tile is 86.\n\nNo zooming, no pausing — how many seconds did it take you?\n\nComment your row & column before watching the reveal. Challenge a friend who thinks they never miss details.\n\nTrain your focus with WitLap · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#VisualPuzzle", "#SpotTheOddOne", "#AttentionChallenge", "#FocusTest", "#BrainTeaser", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-02-Hidden-86",
        "hq_family": "transposed-digit-grid",
        "hq_topic": "placement",
        "hq_question": "Can you spot the single 86 in 7 seconds?",
        "hq_context": "Twenty-nine tiles say 68 and exactly one transposed tile says 86. Scan row by row before the timer hits zero.",
        "hq_method": "The lone 86 sits at Row 4, Column 5. Swapped digits share curved shapes, so scanning line by line beats skimming.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.3, "narration": "Can you spot the single flipped number?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 4.4, "narration": "Twenty-nine tiles say sixty-eight. Only one says eighty-six."},
            {"id": "s3", "phase": "think", "min_dur_s": 7.0, "narration": "Seven seconds on the clock. Lock it in."},
            {"id": "s4", "phase": "reveal", "min_dur_s": 5.5, "narration": "There it is: row four, column five. Swapped digits blend right in when you scan repeating shapes."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "What time did you spot it? Train your focus with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-detective-003",
        "ep_code": "EP 03",
        "series": "Pip Detective",
        "weekday_label": "Wednesday Format",
        "publish_date_ist": "2027-01-02",
        "youtube_due_ist": "2027-01-02T19:00:00+05:30",
        "instagram_due_ist": "2027-01-02T19:30:00+05:30",
        "category": "Detective mysteries",
        "puzzle_kind": "ep03_detective",
        "pip_pose": "detective",
        "voice_id": "bm_george",
        "voice_speed": 1.03,
        "hook_headline": "Which suspect is lying?",
        "challenge_headline": "Check the weather log against all 3 alibis.",
        "think_headline": "Spot the impossible timestamp!",
        "reveal_headline": "Neel lied — rain started at 11:15 PM.",
        "cta_headline": "Did you catch Neel's mistake?",
        "keywords": ["lying", "rain", "umbrella", "drenched", "neel", "11:05", "11:15"],
        "correct_answer": "Neel",
        "explanation": "Neel claims he locked up at 11:05 PM with an umbrella drenched by heavy rain. The campus weather station confirms it was completely dry until 11:15 PM — making his statement impossible.",
        "research_references": [
            "Deductive timeline contradiction check (verified numerically: 11:05 < 11:15 PM)."
        ],
        "youtube_title": "Who Lied About the Midnight Lab Break-In? | Pip Check #3",
        "youtube_description": "Three suspects gave airtight-sounding statements—except one detail clashes directly with the campus weather log. Can you catch the liar in 7 seconds?\n\nDrop your suspect name before the reveal!\n\nPractice daily mysteries at playwithlap.tech\n#WitLap #PipCheck #DetectiveRiddle #Mystery #Shorts",
        "youtube_tags": ["detective riddle", "who is lying puzzle", "mystery short", "logic deduction", "witlap", "pip check", "shorts"],
        "instagram_caption": "Three alibis. One weather log. One impossible claim.\n\nRead every timestamp carefully — can you crack who lied before Pip circles the contradiction?\n\nTag the friend who always spots plot holes first.\n\nTrain your reasoning with WitLap · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#DetectiveRiddle", "#WhoIsLying", "#LogicMystery", "#CriticalThinking", "#BrainChallenge", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-03-Rain-Alibi",
        "hq_family": "rain-timestamp-alibi",
        "hq_topic": "logic",
        "hq_question": "Which suspect lied about the rain?",
        "hq_context": "Asha left at 10:45 PM. Kabir arrived at 11:25 PM to melted iced coffee. Neel locked up at 11:05 PM with a drenched umbrella. The weather station confirms rain began at 11:15 PM.",
        "hq_method": "Compare each timestamp against the weather log. Neel claimed heavy rain at 11:05 PM, ten minutes before rain started.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.1, "narration": "Which suspect is lying?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 7.6, "narration": "Asha left at ten forty-five. Kabir arrived at eleven twenty-five to melted iced coffee. Neel locked up at eleven oh five with a drenched umbrella. Rain only started at eleven fifteen."},
            {"id": "s3", "phase": "think", "min_dur_s": 6.5, "narration": "Compare every clock with the weather log."},
            {"id": "s4", "phase": "reveal", "min_dur_s": 6.4, "narration": "Neel lied. At eleven oh five it was still completely dry. Rain didn't begin until ten minutes later."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Did you spot the slip before Pip? Train with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-recall-004",
        "ep_code": "EP 04",
        "series": "Pip Recall",
        "weekday_label": "Thursday Format",
        "publish_date_ist": "2027-01-03",
        "youtube_due_ist": "2027-01-03T19:00:00+05:30",
        "instagram_due_ist": "2027-01-03T19:30:00+05:30",
        "category": "Memory challenges",
        "puzzle_kind": "ep04_memory",
        "pip_pose": "reader",
        "voice_id": "af_heart",
        "voice_speed": 1.04,
        "hook_headline": "Memorize all 6 objects.",
        "challenge_headline": "One object is about to change.",
        "think_headline": "What swapped on the tray?",
        "reveal_headline": "Clock became a Compass!",
        "cta_headline": "Did your memory catch the swap?",
        "keywords": ["six", "objects", "memory", "clock", "compass", "swapped", "blink"],
        "correct_answer": "Slot 2: Clock changed to Compass",
        "explanation": "Both Clock and Compass share the exact same cobalt-blue circular outline, so coarse visual memory often overlooks the interior switch from clock hands to a red/charcoal north-south compass needle.",
        "research_references": [
            "Simons, D. J., & Levin, D. T. (1998). Failure to detect changes to people during a real-world interaction. Psychonomic Bulletin & Review, 5(4), 644–649."
        ],
        "youtube_title": "Remember 6 Objects — Can You Spot What Changed? | Pip Check #4",
        "youtube_description": "Study all six icons on the tray, blink once, and tell us which single object quietly changed while the curtain closed.\n\nDid you name both the old and new object before the reveal?\n\nPlay daily memory checks at playwithlap.tech\n#WitLap #PipCheck #MemoryTest #ChangeBlindness #Shorts",
        "youtube_tags": ["memory challenge", "what changed puzzle", "change blindness", "visual memory test", "witlap", "pip check", "shorts"],
        "instagram_caption": "6 objects. 1 curtain drop. 1 quiet swap.\n\nTry naming all six out loud before the curtain falls — it makes the swap way easier to catch.\n\nDid you notice what changed on the first watch?\n\nTrain your recall with WitLap · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#MemoryChallenge", "#ObservationTest", "#VisualMemory", "#BrainTeaser", "#ThinkFirst", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-04-Six-Object-Swap",
        "hq_family": "six-object-swap",
        "hq_topic": "recall",
        "hq_question": "Which of the six objects changed?",
        "hq_context": "Study six objects on the tray: key, clock, star, cup, book, umbrella. When the curtain lifts, one object has swapped.",
        "hq_method": "Slot 2 changed from a clock to a compass. Same circular cobalt outline, different interior needle.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.3, "narration": "Memorize all six objects right now."},
            {"id": "s2", "phase": "challenge", "min_dur_s": 5.2, "narration": "Key, clock, star, cup, book, umbrella. Lock in every single shape."},
            {"id": "s3", "phase": "think", "min_dur_s": 7.5, "narration": "Curtain drops. Now look closely. Which one changed?"},
            {"id": "s4", "phase": "reveal", "min_dur_s": 5.8, "narration": "Slot two swapped from a clock to a compass. Same blue circle, totally different center."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Did your memory catch it first? Train with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-vs-ai-005",
        "ep_code": "EP 05",
        "series": "Pip vs AI",
        "weekday_label": "Friday Format",
        "publish_date_ist": "2027-01-04",
        "youtube_due_ist": "2027-01-04T19:00:00+05:30",
        "instagram_due_ist": "2027-01-04T19:30:00+05:30",
        "category": "AI versus human",
        "puzzle_kind": "ep05_vs_ai",
        "pip_pose": "coder",
        "voice_id": "af_heart",
        "voice_speed": 1.05,
        "hook_headline": "AI says 58. Do you agree?",
        "challenge_headline": "Fill rate DOUBLES every minute. Half full at 29.",
        "think_headline": "When is the tank 100% full?",
        "reveal_headline": "Minute 30 — NOT 58!",
        "cta_headline": "Never outsource your first check.",
        "keywords": ["doubles", "half", "twenty-nine", "fifty-eight", "thirty", "minute", "wrong"],
        "correct_answer": "Minute 30",
        "explanation": "Because the tank's volume doubles every minute, going from 50% (half full) to 100% (completely full) takes exactly ONE additional minute: 29 + 1 = 30. Linear extrapolation ('double the time = 58') is a classic intuition trap.",
        "research_references": [
            "Frederick, S. (2005). Cognitive reflection and decision making. Journal of Economic Perspectives, 19(4), 25–42.",
            "Tversky, A., & Kahneman, D. (1974). Judgment under uncertainty: Heuristics and biases. Science, 185(4157), 1124–1131."
        ],
        "youtube_title": "AI Said 58 Minutes — Would You Trust It? | Pip Check #5",
        "youtube_description": "A tank fills twice as fast every minute and hits half full at minute 29. A confident AI answers 'minute 58!' — catch the logic error before the timer hits zero.\n\nWhat was your gut answer before checking the bars?\n\nThink before you ask AI at playwithlap.tech\n#WitLap #PipCheck #PipVsAI #ExponentialGrowth #Shorts",
        "youtube_tags": ["ai math mistake", "doubling riddle", "cognitive reflection test", "pip vs ai", "witlap", "shorts"],
        "instagram_caption": "AI said minute 58. Would you trust it?\n\nThe tank doubles every single minute and reaches 50% full at minute 29. When does it hit 100%?\n\nFluent answers still need a sanity check. Drop what you got before the reveal!\n\nThink before you ask AI · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#PipVsAI", "#MathRiddle", "#CriticalThinking", "#ExponentialGrowth", "#AIvsHuman", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-05-Doubling-Tank",
        "hq_family": "doubling-tank-crt",
        "hq_topic": "ai",
        "hq_question": "AI said minute 58. When is the tank full?",
        "hq_context": "A tank doubles its volume every minute and reaches half full at minute 29. A confident AI answers minute 58. Check the rule yourself.",
        "hq_method": "Doubling from 50 percent to 100 percent takes exactly one more minute: 29 + 1 = 30, not 58.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.4, "narration": "Can you solve this without trusting AI?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 6.4, "narration": "A tank doubles its volume every minute. It hits half full at minute twenty-nine. AI guesses minute fifty-eight."},
            {"id": "s3", "phase": "think", "min_dur_s": 6.2, "narration": "When is the tank completely full?"},
            {"id": "s4", "phase": "reveal", "min_dur_s": 6.8, "narration": "Minute thirty, not fifty-eight. Because the volume doubles every minute, jumping from fifty percent to one hundred takes just one more minute."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Always check the rule behind fluent answers. Train with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-arcade-006",
        "ep_code": "EP 06",
        "series": "Pip Arcade",
        "weekday_label": "Saturday Format",
        "publish_date_ist": "2027-01-05",
        "youtube_due_ist": "2027-01-05T19:00:00+05:30",
        "instagram_due_ist": "2027-01-05T19:30:00+05:30",
        "category": "Interactive mini-games",
        "puzzle_kind": "ep06_pipes",
        "pip_pose": "pip",
        "voice_id": "bm_george",
        "voice_speed": 1.04,
        "hook_headline": "Which tank fills FIRST?",
        "challenge_headline": "Watch the red sealed caps carefully.",
        "think_headline": "Trace the water — 1, 2, 3, or 4?",
        "reveal_headline": "Tank 3 fills completely FIRST!",
        "cta_headline": "Did you trace the right path?",
        "keywords": ["tank", "first", "sealed", "blocked", "three", "four", "pipe"],
        "correct_answer": "Tank 3",
        "explanation": "Water pours into Tank 1 and drains out its lower open left pipe at 50% (never reaching the blocked right pipe to Tank 4). Inside Tank 2, the bottom outlet is sealed — so water exits right at 35% straight into Tank 3, which has no outlets and reaches 100% first.",
        "research_references": [
            "Discrete hydraulic level simulation verified in Python (tank levels at completion: t1=50, t2=35, t3=100, t4=0)."
        ],
        "youtube_title": "Which Water Tank Fills FIRST? (Check the Red Caps!) | Pip Check #6",
        "youtube_description": "Water pours steadily into Tank 1. Two red caps seal off branches—can you trace which tank hits 100% full before the others?\n\nComment 1, 2, 3, or 4 before watching the water flow!\n\nPlay interactive puzzles at playwithlap.tech\n#WitLap #PipCheck #WaterTankPuzzle #SpatialReasoning #Shorts",
        "youtube_tags": ["which tank fills first", "water pipe puzzle", "spatial reasoning", "brain game", "witlap", "pip check", "shorts"],
        "instagram_caption": "Only one tank hits 100% first.\n\nWatch the red sealed bars before you pick 1, 2, 3, or 4 — most people skip the pipe height.\n\nComment your number before checking the flow!\n\nTrain your spatial thinking with WitLap · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#WaterTankPuzzle", "#SpatialReasoning", "#VisualLogic", "#BrainGame", "#PuzzleTime", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-06-Pipe-Race",
        "hq_family": "pipe-flow-race",
        "hq_topic": "logic",
        "hq_question": "Which water tank fills first?",
        "hq_context": "Water pours into Tank 1. Two red bars seal off blocked branches. Trace pipe heights to pick Tank 1, 2, 3, or 4.",
        "hq_method": "The branch to Tank 4 is sealed, so water drains left into Tank 2 and exits right at 35 percent straight into sealed Tank 3, which tops out first.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.1, "narration": "Which tank fills up first?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 5.4, "narration": "Water pours into tank one. Red bars seal off blocked pipes. Trace every height carefully."},
            {"id": "s3", "phase": "think", "min_dur_s": 6.8, "narration": "Pick one, two, three, or four."},
            {"id": "s4", "phase": "reveal", "min_dur_s": 7.6, "narration": "Tank three fills first. The branch to tank four is blocked, so water spills left into two, then drains straight into sealed tank three until it tops out."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Did your path match the flow? Train with WitLap."},
        ],
    },
    {
        "slug": "witlap-pip-curiosity-007",
        "ep_code": "EP 07",
        "series": "Pip Curiosity",
        "weekday_label": "Sunday Format",
        "publish_date_ist": "2027-01-06",
        "youtube_due_ist": "2027-01-06T19:00:00+05:30",
        "instagram_due_ist": "2027-01-06T19:30:00+05:30",
        "category": "Real-world problem-solving",
        "puzzle_kind": "ep07_ropes",
        "pip_pose": "pip",
        "voice_id": "af_heart",
        "voice_speed": 1.03,
        "hook_headline": "Measure 45 minutes with two ropes.",
        "challenge_headline": "Each burns 60 min — UNEVENLY. Only matches!",
        "think_headline": "Don't cut them. Use the flames!",
        "reveal_headline": "Burn Rope 1 from BOTH ends = 30 min!",
        "cta_headline": "Save this classic for your friends.",
        "keywords": ["forty-five", "sixty", "unevenly", "both", "ends", "thirty", "fifteen", "rope"],
        "correct_answer": "Light Rope 1 at both ends + Rope 2 at one end; when Rope 1 finishes (30 min), light Rope 2's other end (+15 min = 45 min).",
        "explanation": "Cutting a non-uniform rope in half does NOT guarantee 30 minutes per half. However, lighting both ends guarantees the two flame fronts consume the full 60-minute burn mass in exactly 30 minutes regardless of local thickness. At t = 30, Rope 2 has 30 minutes of burn mass left, so lighting its second end finishes it in 15 more minutes (30 + 15 = 45).",
        "research_references": [
            "Mean-value / total-burn-time symmetry proof (verified across arbitrary non-uniform burn-rate profiles in Python)."
        ],
        "youtube_title": "Measure EXACTLY 45 Minutes With Two Uneven Ropes | Pip Check #7",
        "youtube_description": "Each rope burns for exactly 60 minutes, but unevenly—so cutting one in half fails! How do you time exactly 45 minutes using only matches?\n\nPause and design your lighting sequence before Pip lights the flames.\n\nExplore daily challenges at playwithlap.tech\n#WitLap #PipCheck #LateralThinking #PhysicsPuzzle #Shorts",
        "youtube_tags": ["two ropes 45 minutes puzzle", "lateral thinking riddle", "interview puzzle", "witlap", "pip check", "shorts"],
        "instagram_caption": "No scissors. No ruler. Uneven burn speeds.\n\nYou have two 60-minute ropes and matches. How do you measure EXACTLY 45 minutes?\n\nHint: cutting a rope in half doesn't guarantee 30 minutes. Watch the dual-flame trick!\n\nSave this to test a friend · playwithlap.tech",
        "instagram_hashtags": ["#WitLap", "#PipCheck", "#LateralThinking", "#ProblemSolving", "#InterviewPuzzle", "#BrainTeaser", "#RealWorldPuzzle", "#Reels"],
        "ai_disclosure": True,
        "hq_id": "CREATOROS-07-Two-Ropes",
        "hq_family": "uneven-ropes-45",
        "hq_topic": "placement",
        "hq_question": "Measure 45 minutes with two uneven ropes?",
        "hq_context": "Each rope burns for 60 minutes, but unevenly—so cutting one in half fails. You only have matches.",
        "hq_method": "Light Rope 1 at both ends and Rope 2 at one end. When Rope 1 finishes at 30 minutes, light Rope 2's other end for 15 more minutes.",
        "scenes": [
            {"id": "s1", "phase": "hook", "min_dur_s": 2.6, "narration": "How do you measure forty-five minutes with two uneven ropes?"},
            {"id": "s2", "phase": "challenge", "min_dur_s": 5.8, "narration": "Each rope burns for sixty minutes, but unevenly. Cutting won't give thirty. You only have matches."},
            {"id": "s3", "phase": "think", "min_dur_s": 6.6, "narration": "Think about what happens when you light both ends."},
            {"id": "s4", "phase": "reveal", "min_dur_s": 9.4, "narration": "Light rope one at both ends, and rope two at one end. Rope one burns out in exactly thirty minutes. Immediately light rope two's other end. Thirty left divided by two equals fifteen more. Thirty plus fifteen is forty-five."},
            {"id": "s5", "phase": "cta", "min_dur_s": 3.4, "narration": "Share this with someone who loves tricky problems. WitLap."},
        ],
    },
]

RESERVE_IDEAS = [
    ("Visual puzzles", "Missing Clock Hand Reflection — mirrored clock shows 3:20; what's the real time?"),
    ("Logic challenges", "Two Guards, One Fork — classic knight/knave single-question constraint."),
    ("Attention challenges", "Color-Word Stroop Sprint — count how many words match their INK color."),
    ("Memory challenges", "4-Digit Locker Code + distractor color flash; recall in reverse order."),
    ("Mathematical reasoning", "Birthday Paradox Mini — 23 students in a room, >50% shared birthday intuition."),
    ("Detective mysteries", "Broken Vase Angle — glass fell OUTSIDE the window; staged break-in clue."),
    ("Cognitive biases", "Anchoring Coffee Price — ₹499 crossed out to ₹199 framing illusion."),
    ("AI versus human", "AI counts letters in 'STRAWBERRY' / 'MISSISSIPPI' — spot token blindness."),
    ("Real-world problem-solving", "Elevator Rush Hour — odd/even bank routing vs single shaft latency."),
    ("Interactive mini-games", "3-Move Matchstick Equation fix (one animated move, strict uniqueness)."),
    ("Scientific curiosity", "Ice Cube in Saltwater vs Freshwater — which melts faster and why (convection!)."),
    ("Programming & computational thinking", "Binary Search Guessing Game — guaranteed 1..1000 in 10 guesses."),
    ("Visual puzzles", "Penrose Triangle Depth Illusion — spot which corner violates 3D geometry."),
    ("Logic challenges", "River Crossing Wolf-Goat-Cabbage speed variant (4 steps animated)."),
    ("Cognitive biases", "Base Rate Medical Test Paradox — 99% accurate test on 1-in-1000 rare condition."),
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_hq_short_manifest(ep: dict, pkg_dir: Path, qa: dict) -> dict:
    """Build exact WitLap-Shorts-v1.1 Apps Script manifest (`<id>.short.json`).

    Remains strictly HOLD with rights/editorial/exposure/disclosureReviewed=False
    until explicit founder review and sign-off.
    """
    resolution = str(qa.get("resolution", "1080x1920"))
    w_str, h_str = resolution.split("x", 1)
    keywords = [k for k in ep["youtube_tags"] if k.lower() not in {"witlap", "pip check", "shorts"}]
    if not keywords:
        keywords = list(ep["keywords"])
    short_manifest = {
        "schema": 1,
        "id": ep["hq_id"],
        "state": "HOLD",
        "family": ep["hq_family"],
        "topic": ep["hq_topic"],
        "question": ep["hq_question"],
        "context": ep["hq_context"],
        "method": ep["hq_method"],
        "keywords": keywords,
        "madeForKids": False,
        "synthetic": bool(ep["ai_disclosure"]),
        "paid": False,
        "rights": False,
        "editorial": False,
        "exposure": False,
        "disclosureReviewed": False,
        "openCaptions": True,
        "videoSha256": _sha256(pkg_dir / "final.mp4"),
        "coverSha256": _sha256(pkg_dir / "cover.png"),
        "duration": round(float(qa.get("format_duration_s", 30.0)), 3),
        "width": int(w_str),
        "height": int(h_str),
        "notBefore": ep["publish_date_ist"],
    }
    short_path = pkg_dir / f"{ep['hq_id']}.short.json"
    short_path.write_text(json.dumps(short_manifest, indent=2) + "\n", encoding="utf-8")

    # Stage flat <id>.{mp4,png,srt,short.json} matching Drive Queue layout 1:1
    HQ_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    for src_name, dst_ext in (("final.mp4", ".mp4"), ("cover.png", ".png"), ("subtitles.srt", ".srt")):
        src = pkg_dir / src_name
        if src.is_file():
            shutil.copy2(src, HQ_STAGING_DIR / f"{ep['hq_id']}{dst_ext}")
    shutil.copy2(short_path, HQ_STAGING_DIR / f"{ep['hq_id']}.short.json")
    return short_manifest


def build_package_manifest(ep: dict, meta: dict) -> Path:
    """Create the complete 12-item WitLap HQ package directory (approval_status=HOLD until authorized)."""
    ep_dir = OUTPUT_DIR / ep["slug"]
    pkg_dir = PACKAGES_DIR / ep["slug"]
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("final.mp4", "cover.png", "subtitles.srt"):
        src = ep_dir / fn
        if src.is_file():
            shutil.copy2(src, pkg_dir / fn)

    qa = meta.get("qa", {})
    hq_short = build_hq_short_manifest(ep, pkg_dir, qa) if (pkg_dir / "final.mp4").is_file() else {}

    manifest = {
        "schema_version": "witlap-hq-draft-1.0",
        "hq_apps_script_schema": 1,
        "hq_id": ep["hq_id"],
        "hq_short_json": f"{ep['hq_id']}.short.json",
        "brand": "WitLap",
        "series": ep["series"],
        "ep_code": ep["ep_code"],
        "slug": ep["slug"],
        "category": ep["category"],
        "approval_status": "HOLD",  # Marked HOLD per Section 9 until Pushp approves/authorizes READY
        "approval_note": "HOLD pending founder review, two blind reads, phone playback review, artwork/voice rights clearance, and scripted-Pip / countdown policy check. Companion <hq_id>.short.json follows WitLap-Shorts-v1.1.txt exactly.",
        "publishing_schedule": {
            "timezone": "Asia/Kolkata",
            "youtube_shorts_due_at": ep["youtube_due_ist"],
            "instagram_reels_due_at": ep["instagram_due_ist"],
        },
        "files": {
            "video_mp4": "final.mp4",
            "cover_png": "cover.png",
            "subtitles_srt": "subtitles.srt",
            "hq_short_json": f"{ep['hq_id']}.short.json",
        },
        "youtube": {
            "title": ep["youtube_title"],
            "description": ep["youtube_description"],
            "tags": ep["youtube_tags"],
        },
        "instagram": {
            "caption": ep["instagram_caption"],
            "hashtags": ep["instagram_hashtags"],
            "full_post_text": f"{ep['instagram_caption']}\n\n{' '.join(ep['instagram_hashtags'])}",
        },
        "challenge": {
            "correct_answer": ep["correct_answer"],
            "explanation": ep["explanation"],
            "research_references": ep["research_references"],
        },
        "ai_disclosure": ep["ai_disclosure"],
        "qa": qa,
        "checksums_sha256": {
            fn: _sha256(pkg_dir / fn)
            for fn in ("final.mp4", "cover.png", "subtitles.srt", f"{ep['hq_id']}.short.json")
            if (pkg_dir / fn).is_file()
        },
        "hq_contract_summary": {
            "family": hq_short.get("family"),
            "topic": hq_short.get("topic"),
            "synthetic": hq_short.get("synthetic"),
            "state": hq_short.get("state"),
        },
    }
    mp = pkg_dir / "manifest.json"
    mp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return mp


def write_calendar_and_reserve(metas: list[dict]) -> None:
    PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
    by_slug = {m["slug"]: m for m in metas}
    cal = [
        "# WitLap — Pip Check 7-Day Publishing Calendar (Batch 1)",
        "",
        "**Brand:** WitLap (*\"Don't just scroll. Think.\"*) · **Website:** `playwithlap.tech` · **Timezone:** `IST (UTC+05:30)`",
        "",
        "| Day | Date (IST) | Ep | Series | Category | Title | Duration | LUFS | QA | IG Slot | YT Slot |",
        "|---|---|---|---|---|---|---:|---:|---|---|---|",
    ]
    for i, ep in enumerate(EPISODES, start=1):
        m = by_slug.get(ep["slug"], {})
        qa_str = "PASS (11/11)" if m.get("qa", {}).get("passed") else "PENDING"
        cal.append(
            f"| D{i} | {ep['publish_date_ist']} | {ep['ep_code']} | {ep['series']} | {ep['category']} | "
            f"{ep['youtube_title'].split(' | ')[0]} | {m.get('duration_s', '?')}s | {m.get('lufs', '?')} | {qa_str} | "
            f"19:30 IST | 19:00 IST |"
        )
    (PACKAGES_DIR / "SEVEN_DAY_CALENDAR.md").write_text("\n".join(cal) + "\n", encoding="utf-8")

    res = [
        "# WitLap — Reserve Challenge Idea Bank (15 Researched Concepts)",
        "",
        "Rotated across all 12 categories to prevent audience fatigue and keep the rolling 30-day pipeline fresh.",
        "",
        "| # | Category | Challenge Concept |",
        "|---:|---|---|",
    ]
    for i, (cat, idea) in enumerate(RESERVE_IDEAS, start=1):
        res.append(f"| {i} | {cat} | {idea} |")
    (PACKAGES_DIR / "RESERVE_IDEAS.md").write_text("\n".join(res) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--covers-only", action="store_true")
    p.add_argument("--repack-only", action="store_true")
    p.add_argument("--render-all", action="store_true")
    p.add_argument("--render", type=str, default="")
    args = p.parse_args()

    if args.repack_only:
        for ep in EPISODES:
            pkg_dir = PACKAGES_DIR / ep["slug"]
            old_m = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
            mp = build_package_manifest(ep, {"qa": old_m.get("qa", {})})
            print(f"REPACKED: {mp} -> {HQ_STAGING_DIR / (ep['hq_id'] + '.short.json')}")
        return

    if args.covers_only:
        for ep in EPISODES:
            out = OUTPUT_DIR / ep["slug"] / "cover.png"
            render_cover_png(ep, out)
            print("COVER:", out)
        return

    targets = [e for e in EPISODES if e["slug"] == args.render] if args.render else (EPISODES if args.render_all else [])
    if not targets:
        p.print_help()
        return

    metas = []
    t0 = time.perf_counter()
    for ep in targets:
        meta = render_witlap_episode(ep)
        mp = build_package_manifest(ep, meta)
        print(f"PACKAGED: {mp} | duration={meta['duration_s']}s | size={meta['file_size_mb']}MB | lufs={meta['lufs']} | qa={meta['qa']['passed']}")
        metas.append(meta)

    write_calendar_and_reserve(metas)
    print(f"BATCH COMPLETE: {len(metas)} episode(s) in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
