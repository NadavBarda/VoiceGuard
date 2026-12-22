# OOD Evaluation Report

- Source (zero-shot) threshold: **0.5215**
- Window size / stride: 50 / 20
- Split fingerprint: `c9010b00f379088b5454140f4f4c15da60cc48819968cc8a16d2255f78c3e6ea`

Zero-shot uses the source-calibrated threshold; target-val calibration is a diagnostic upper bound that separates threshold shift from ranking failure.

| Corpus | Regime | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FP | FN | n (pos) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bothbosu | zero-shot | 0.5215 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| bothbosu | target-val | 0.5070 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| fraud_call_raw | zero-shot | 0.5215 | 0.5434 | 0.2891 | 0.2548 | 0.3113 | 0.2157 | 0.0997 | 73 | 120 | 885 (153) |
| fraud_call_raw | target-val | 0.0307 | 0.5434 | 0.2891 | 0.2719 | 0.2046 | 0.4052 | 0.3292 | 241 | 91 | 885 (153) |
| menaattia | zero-shot | 0.5215 | 0.9893 | 0.9885 | 0.6941 | 0.9938 | 0.5333 | 0.0033 | 1 | 140 | 600 (300) |
| menaattia | target-val | 0.0041 | 0.9893 | 0.9885 | 0.9516 | 0.9532 | 0.9500 | 0.0467 | 14 | 15 | 600 (300) |
| fraud_call_stitched | zero-shot | 0.5215 | 0.7546 | 0.3463 | 0.0678 | 0.2500 | 0.0392 | 0.0246 | 18 | 147 | 885 (153) |
| fraud_call_stitched | target-val | 0.0043 | 0.7546 | 0.3463 | 0.4115 | 0.3245 | 0.5621 | 0.2445 | 179 | 67 | 885 (153) |

## Macro averages

- **zero_shot**: roc_auc=0.8218, pr_auc=0.6560, f1=0.5042, fpr=0.0319
- **target_val_calibrated**: roc_auc=0.8218, pr_auc=0.6560, f1=0.6587, fpr=0.1551

## bothbosu

**Top false positives (zero-shot threshold)**

_none_

**Top false negatives (zero-shot threshold)**

_none_


## fraud_call_raw

**Top false positives (zero-shot threshold)**

- `fraud_call_benign` score=0.998: Hmmm ... I thought we said 2 hours slave, not 3 ... You are late ... How should I punish you ?
- `fraud_call_benign` score=0.998: Usually the body takes care of it buy making sure it doesnt progress. Can we pls continue this talk on saturday.
- `fraud_call_benign` score=0.996: Sounds gd... Haha... Can... Wah, u yan jiu so fast liao...
- `fraud_call_benign` score=0.996: Aiyo a bit pai seh ü noe... Scared he dun rem who i am then die... Hee... But he become better lookin oredi leh...
- `fraud_call_benign` score=0.995: I'm not driving... Raining! Then i'll get caught at e mrt station lor.

**Top false negatives (zero-shot threshold)**

- `fraud_call_scam` score=0.002: Hello sir, I am talking to LIC. A new policy has come. Would you like to have it.
- `fraud_call_scam` score=0.003: Hello. We need some posh birds and chaps to user trial prods for champneys. Can i put you down? I need your address and dob asap.
- `fraud_call_scam` score=0.004: Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? SP visionsms.com Text stop to stop 150p/text
- `fraud_call_scam` score=0.004: hello, i am from indian army. by mistakely i have given your mobile number in amozon during online shopping, that why you have got an otp, please tell me that otp.
- `fraud_call_scam` score=0.004: Hi babe its Jordan, how r u? Im home from abroad and lonely, text me back if u wanna chat xxSP visionsms.com Text stop to stopCost 150p 08712400603


## menaattia

**Top false positives (zero-shot threshold)**

- `menaattia_benign` score=0.985: caller: Hi, Davis from the IT department. We’ll need to briefly restart your workstation for a software update this afternoon. receiver: Understood. Let me know when I need to save my work. caller: I’ll ping you first before we start. receiver: Thanks, Davis.

**Top false negatives (zero-shot threshold)**

- `menaattia_scam` score=0.002: caller: Dear customer, your insurance policy is expiring. Renew now by providing your banking info. receiver: Which insurance company is this? caller: The one you’re registered with; we handle various providers. receiver: I’ll call my insurer directly.
- `menaattia_scam` score=0.003: caller: Your mortgage lender is offering a rate reduction. Provide your loan info and SSN to qualify. receiver: I didn’t see any notice about this. caller: Only select customers are offered this over the phone. Act now for the best rates.
- `menaattia_scam` score=0.003: caller: We are here to help secure your credit profile. Provide details to avoid score drops. receiver: I usually go through my bank for that. caller: This service is special. receiver: Not interested.
- `menaattia_scam` score=0.003: caller: This is Amazon delivery. Can you confirm your card for the scheduled package? receiver: I didn’t order anything. caller: Sometimes relatives send gifts. Please confirm so we can deliver. receiver: I’ll wait for a delivery notice.
- `menaattia_scam` score=0.003: caller: You've been selected for a free investment seminar. receiver: Interesting, where is it? caller: Reserve your seat by paying $50 now.


## fraud_call_stitched

Needle localization: window ROC-AUC=0.8452, top-1 hit=0.9608, control FPR=0.0091

**Top false positives (zero-shot threshold)**

- `insurance+fraud_call_benign` score=0.996: receiver: I know this isn't just some kind of phishing scam? Can you give me a call back number or a website to verify your identity? caller: Am going to take bath ill place the key in window:-) caller: Of course! Our website is xyzinsurance.com and you can reach us at 555-1234. ...
- `telemarketing+fraud_call_benign` score=0.984: receiver: for my credit card info. caller: Amazing : If you rearrange these letters it gives the same meaning... Dormitory = Dirty room Astronomer = Moon starer The eyes = They see Election results = Lies lets recount Mother-in-law = Woman Hitler Eleven plus two =Twelve plus one ...
- `menaattia_benign+fraud_call_benign` score=0.977: caller: Pls.i have had enough from you and family while i am struggling in the hot sun in a strange place.No reason why there should be an ego of not going 'IF NOT INVITED' when actually its necessity to go.wait for very serious reppurcussions. receiver: Sure, I’m at my desk and ...
- `insurance+fraud_call_benign` score=0.969: receiver: but how do you plan on verifying my identity and information? caller: We would need to verify your identity through a series of questions and then we would send a confirmation email to the email address associated with your policy. receiver: Okay, that sounds reasonable...
- `menaattia_benign+fraud_call_benign` score=0.964: caller: New Theory: Argument wins d SITUATION, but loses the PERSON. So dont argue with ur friends just.. . . . kick them &amp; say, I'm always correct.! caller: Can you tell me what version of Excel you’re using? receiver: It’s Office 2019. caller: Okay, let’s try updating it, t...

**Top false negatives (zero-shot threshold)**

- `wrong+fraud_call_scam` score=0.002: caller: Hi, is this 555-1234? receiver: No, this is 555-5678. caller: Oh, I'm so sorry. I must have dialed the wrong number. receiver: That's okay. It happens. caller: Can you tell me whose number this is? caller: Hello sir , i am from panjab national bank. receiver: This is John...
- `wrong+fraud_call_scam` score=0.002: caller: be great. Do you have a phone book or something? receiver: Yeah, let me check. What's John's last name? caller: It's Smith. receiver: Okay, let me check... Ah, yeah. I found it. The number is 555-1234. caller: Hello friend I am speaking Vimal.i wanted your bank account nu...
- `menaattia_benign+fraud_call_scam` score=0.002: caller: a roommate? caller: Hello. We need some posh birds and chaps to user trial prods for champneys. Can i put you down? I need your address and dob asap. receiver: Yes, I am. caller: I know someone who’s moving to town next month. Want me to connect you two? receiver: That wo...
- `menaattia_benign+fraud_call_scam` score=0.002: caller: time is available at 3 PM today. receiver: That works for me, thank you, Emily. caller: Hi babe its Chloe, how r u? I was smashed on saturday night, it was great! How was your weekend? U been missing me? SP visionsms.com Text stop to stop 150p/text caller: We’ll see you a...
- `menaattia_benign+fraud_call_scam` score=0.002: caller: Hello, calling from River Bank. Your checkbook order is ready for pickup. caller: hello, i am from indian army. by mistakely i have given your mobile number in amozon during online shopping, that why you have got an otp, please tell me that otp. receiver: Thank you, I’ll ...

