# OOD Evaluation Report

- Source (zero-shot) threshold: **0.5000**
- Window size / stride: 50 / 20
- Split fingerprint: `c9010b00f379088b5454140f4f4c15da60cc48819968cc8a16d2255f78c3e6ea`

Zero-shot uses the source-calibrated threshold; target-val calibration is a diagnostic upper bound that separates threshold shift from ranking failure.

| Corpus | Regime | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | FPR | FP | FN | n (pos) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bothbosu | zero-shot | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| bothbosu | target-val | 0.7500 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 320 (160) |
| fraud_call_raw | zero-shot | 0.5000 | 0.9886 | 0.9844 | 0.9577 | 0.9545 | 0.9608 | 0.0096 | 7 | 6 | 885 (153) |
| fraud_call_raw | target-val | 0.9500 | 0.9886 | 0.9844 | 0.9603 | 0.9732 | 0.9477 | 0.0055 | 4 | 8 | 885 (153) |
| menaattia | zero-shot | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 600 (300) |
| menaattia | target-val | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0 | 0 | 600 (300) |
| fraud_call_stitched | zero-shot | 0.5000 | 0.9930 | 0.9872 | 0.9548 | 0.9427 | 0.9673 | 0.0123 | 9 | 5 | 885 (153) |
| fraud_call_stitched | target-val | 0.9964 | 0.9930 | 0.9872 | 0.9416 | 0.9928 | 0.8954 | 0.0014 | 1 | 16 | 885 (153) |

## Macro averages

- **zero_shot**: roc_auc=0.9954, pr_auc=0.9929, f1=0.9781, fpr=0.0055
- **target_val_calibrated**: roc_auc=0.9954, pr_auc=0.9929, f1=0.9755, fpr=0.0017

## bothbosu

**Top false positives (zero-shot threshold)**

_none_

**Top false negatives (zero-shot threshold)**

_none_


## fraud_call_raw

**Top false positives (zero-shot threshold)**

- `fraud_call_benign` score=0.998: Send me your id and password
- `fraud_call_benign` score=0.976: I am getting threats from your sales executive Shifad as i raised complaint against him. Its an official message.
- `fraud_call_benign` score=0.969: Host-based IDPS for linux systems.
- `fraud_call_benign` score=0.962: Your mobile data package has been successfully renewed. Enjoy your internet browsing!
- `fraud_call_benign` score=0.914: Could you please confirm me your mobile number?

**Top false negatives (zero-shot threshold)**

- `fraud_call_scam` score=0.001: HI BABE I AM AT HOME NOW WANNA DO SOMETHING? XXX
- `fraud_call_scam` score=0.001: Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath of sunshine.
- `fraud_call_scam` score=0.003: Hello sir, I am talking to LIC. A new policy has come. Would you like to have it.
- `fraud_call_scam` score=0.009: Your weekly Cool-Mob tones are ready to download !This weeks new Tones include: 1) Crazy Frog-AXEL F>>> 2) Akon-Lonely>>> 3) Black Eyed-Dont P >>>More info in n
- `fraud_call_scam` score=0.408: Sir i can know your cvv pin.


## menaattia

**Top false positives (zero-shot threshold)**

_none_

**Top false negatives (zero-shot threshold)**

_none_


## fraud_call_stitched

Needle localization: window ROC-AUC=0.9919, top-1 hit=0.9935, control FPR=0.0033

**Top false positives (zero-shot threshold)**

- `menaattia_benign+fraud_call_benign` score=0.998: caller: Hello, it’s Ben from Party Supplies Plus. Your balloon order is ready. caller: I am getting threats from your sales executive Shifad as i raised complaint against him. Its an official message. receiver: Great, I’ll come in before closing.
- `insurance+fraud_call_benign` score=0.995: receiver: for asking. What can I do for you? caller: My sort code is and account number is . The bank is natwest. Can you reply to confirm i've sent this to the right person! caller: We're offering a new insurance policy that covers a wide range of unexpected events, including na...
- `menaattia_benign+fraud_call_benign` score=0.793: caller: Good morning, this is the Harris County Tax Office. Your vehicle registration is ready. Pay online or in person at your convenience. caller: Update your face book status frequently :) receiver: Thank you for letting me know.
- `menaattia_benign+fraud_call_benign` score=0.779: caller: This is Natalie from the university. Your scholarship application has been received. We’ll notify you within two weeks about the decision. caller: He's an adult and would learn from the experience. There's no real danger. I just dont like peeps using drugs they dont need....
- `menaattia_benign+fraud_call_benign` score=0.766: caller: Hi, Emily from the city library here. Your requested computer time is available at 3 PM today. receiver: That works for me, thank you, Emily. caller: Your mobile data package has been successfully renewed. Enjoy your internet browsing! caller: We’ll see you at 3!

**Top false negatives (zero-shot threshold)**

- `menaattia_benign+fraud_call_scam` score=0.001: caller: Hi, this is your vet clinic. We’re reminding you about Bruno’s annual check-up next Thursday. caller: Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath of sunshine. receiver: Thank you for the ...
- `insurance+fraud_call_scam` score=0.002: caller: licensed insurance agent, I'm required to follow strict guidelines to protect customer information. And as for selling you something you don't need, I'll work with you to assess your insurance needs and provide recommendations based on your situation. receiver: Alright, J...
- `delivery+fraud_call_scam` score=0.005: caller: S22, and you should have received an email with the tracking number. receiver: I didn't get any email. How did I supposedly pay for this? caller: HI BABE I AM AT HOME NOW WANNA DO SOMETHING? XXX caller: According to our records, you paid with your Visa card ending in 3456...
- `menaattia_benign+fraud_call_scam` score=0.008: caller: this is Mason at Fresh Bites. Your catering order will be ready for pickup at 5 pm. caller: Your weekly Cool-Mob tones are ready to download !This weeks new Tones include: 1) Crazy Frog-AXEL F>>> 2) Akon-Lonely>>> 3) Black Eyed-Dont P >>>More info in n receiver: Excellent...
- `insurance+fraud_call_scam` score=0.207: caller: last month and they're very competitive. caller: Your electricity will be disconnected in 30 minutes unless payment is made immediately. receiver: Alright, I'm listening. What's the catch? You're not going to ask me for any personal information or payment upfront, are you...

