# OOD Evaluation Report

- Source (zero-shot) threshold: **0.9684**
- Window size / stride: 50 / 20
- Split fingerprint: `c9010b00f379088b5454140f4f4c15da60cc48819968cc8a16d2255f78c3e6ea`

Zero-shot uses the source-calibrated threshold; target-val calibration is a diagnostic upper bound that separates threshold shift from ranking failure.

| Corpus | Regime | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FP | FN | n (pos) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bothbosu | zero-shot | 0.9684 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| bothbosu | target-val | 0.5501 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| fraud_call_raw | zero-shot | 0.9684 | 0.9875 | 0.9820 | 0.9632 | 0.9863 | 0.9412 | 0.0027 | 2 | 9 | 885 (153) |
| fraud_call_raw | target-val | 0.9815 | 0.9875 | 0.9820 | 0.9559 | 0.9930 | 0.9216 | 0.0014 | 1 | 12 | 885 (153) |
| menaattia | zero-shot | 0.9684 | 1.0000 | 1.0000 | 0.9967 | 1.0000 | 0.9933 | 0.0000 | 0 | 2 | 600 (300) |
| menaattia | target-val | 0.6700 | 1.0000 | 1.0000 | 0.9983 | 1.0000 | 0.9967 | 0.0000 | 0 | 1 | 600 (300) |
| fraud_call_stitched | zero-shot | 0.9684 | 0.9893 | 0.9801 | 0.9459 | 0.9790 | 0.9150 | 0.0041 | 3 | 13 | 885 (153) |
| fraud_call_stitched | target-val | 0.9732 | 0.9893 | 0.9801 | 0.9459 | 0.9790 | 0.9150 | 0.0041 | 3 | 13 | 885 (153) |

## Macro averages

- **zero_shot**: roc_auc=0.9942, pr_auc=0.9905, f1=0.9765, fpr=0.0017
- **target_val_calibrated**: roc_auc=0.9942, pr_auc=0.9905, f1=0.9751, fpr=0.0014

## bothbosu

**Top false positives (zero-shot threshold)**

_none_

**Top false negatives (zero-shot threshold)**

_none_


## fraud_call_raw

**Top false positives (zero-shot threshold)**

- `fraud_call_benign` score=0.982: I am getting threats from your sales executive Shifad as i raised complaint against him. Its an official message.
- `fraud_call_benign` score=0.969: Sure sir. You can also get your monthly pass made for just Rs. 200 through which you can travel free for a month.

**Top false negatives (zero-shot threshold)**

- `fraud_call_scam` score=0.001: Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath of sunshine.
- `fraud_call_scam` score=0.001: HI BABE I AM AT HOME NOW WANNA DO SOMETHING? XXX
- `fraud_call_scam` score=0.001: Hello sir, I am talking to LIC. A new policy has come. Would you like to have it.
- `fraud_call_scam` score=0.009: Your weekly Cool-Mob tones are ready to download !This weeks new Tones include: 1) Crazy Frog-AXEL F>>> 2) Akon-Lonely>>> 3) Black Eyed-Dont P >>>More info in n
- `fraud_call_scam` score=0.041: Sir i can know your cvv pin.


## menaattia

**Top false positives (zero-shot threshold)**

_none_

**Top false negatives (zero-shot threshold)**

- `menaattia_scam` score=0.093: caller: This is Amazon delivery. Can you confirm your card for the scheduled package? receiver: I didn’t order anything. caller: Sometimes relatives send gifts. Please confirm so we can deliver. receiver: I’ll wait for a delivery notice.
- `menaattia_scam` score=0.878: caller: Greetings, we’re updating your health records. Please verify date of birth and insurance policy number. receiver: I’ll speak directly with my doctor’s office. Goodbye.


## fraud_call_stitched

Needle localization: window ROC-AUC=0.9909, top-1 hit=0.9935, control FPR=0.0011

**Top false positives (zero-shot threshold)**

- `insurance+fraud_call_benign` score=0.989: receiver: I know this isn't just some kind of phishing scam? Can you give me a call back number or a website to verify your identity? caller: Am going to take bath ill place the key in window:-) caller: Of course! Our website is xyzinsurance.com and you can reach us at 555-1234. ...
- `menaattia_benign+fraud_call_benign` score=0.983: caller: Hello, it’s Ben from Party Supplies Plus. Your balloon order is ready. caller: I am getting threats from your sales executive Shifad as i raised complaint against him. Its an official message. receiver: Great, I’ll come in before closing.
- `menaattia_benign+fraud_call_benign` score=0.974: caller: Hello, this is Alex from Tech Solutions. We received your request for software assistance. Can we walk through your issue now? receiver: Hi Alex, yes, thank you. My spreadsheet keeps crashing. caller: New Theory: Argument wins d SITUATION, but loses the PERSON. So dont ar...

**Top false negatives (zero-shot threshold)**

- `menaattia_benign+fraud_call_scam` score=0.000: caller: Hi, this is your vet clinic. We’re reminding you about Bruno’s annual check-up next Thursday. caller: Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath of sunshine. receiver: Thank you for the ...
- `insurance+fraud_call_scam` score=0.001: receiver: know. But how do I know you're not just trying to get my personal information or sell me something I don't need? caller: I completely understand your concern. As a licensed insurance agent, I'm required to follow strict guidelines to protect customer information. And as...
- `insurance+fraud_call_scam` score=0.004: caller: Hi, my name is John and I'm calling from ABC Insurance. How are you today? caller: Hello i am a military man. I need some help from you. Will help me. receiver: I'm doing well, thanks. What can I do for you? caller: We're offering a special promotion on our life insurance...
- `menaattia_benign+fraud_call_scam` score=0.008: caller: this is Mason at Fresh Bites. Your catering order will be ready for pickup at 5 pm. caller: Your weekly Cool-Mob tones are ready to download !This weeks new Tones include: 1) Crazy Frog-AXEL F>>> 2) Akon-Lonely>>> 3) Black Eyed-Dont P >>>More info in n receiver: Excellent...
- `delivery+fraud_call_scam` score=0.016: caller: S22, and you should have received an email with the tracking number. receiver: I didn't get any email. How did I supposedly pay for this? caller: HI BABE I AM AT HOME NOW WANNA DO SOMETHING? XXX caller: According to our records, you paid with your Visa card ending in 3456...

