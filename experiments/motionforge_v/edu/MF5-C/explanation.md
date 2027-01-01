# Real Phoneme Lip Sync With espeak-ng IPA (MF5-C_edu)

**1. What**
4-way lip-sync comparison with real silence.

**2. Problem**
Silence flapping & missing closures.

**3. Why**
Viewers spot mismatched M/B/P instantly.

**4. Method**
espeak-ng IPA + DP align + RMS gate + coarticulation.

**5. Old Limit**
Naive letter rules in MF3.

**6. Change**
9 phonetic visemes + anticipation smoothing.

**7. Result**
0.0% silence flap, 100% MBP hit.

**8. Limits**
No neural forced aligner yet.
