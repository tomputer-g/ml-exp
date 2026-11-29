4090 machine:

## Baseline benchmark

Epoch 01/05 | train: 2.938s (20,421/s) loss 0.2646 acc 0.9218 | eval: 0.378s (26,471/s) loss 0.1504 acc 0.9539 | cum: 3.32s
Epoch 02/05 | train: 2.820s (21,280/s) loss 0.1114 acc 0.9658 | eval: 0.382s (26,158/s) loss 0.0998 acc 0.9686 | cum: 6.52s
Epoch 03/05 | train: 2.825s (21,240/s) loss 0.0810 acc 0.9749 | eval: 0.399s (25,050/s) loss 0.0852 acc 0.9728 | cum: 9.74s
Epoch 04/05 | train: 2.768s (21,674/s) loss 0.0610 acc 0.9801 | eval: 0.375s (26,631/s) loss 0.0830 acc 0.9743 | cum: 12.89s
Epoch 05/05 | train: 2.811s (21,344/s) loss 0.0501 acc 0.9837 | eval: 0.378s (26,474/s) loss 0.0744 acc 0.9779 | cum: 16.07s

--- Benchmark Summary ---
Device:               cuda
Setup time:           data 0.031s | model 0.002s
Total active time:    16.075s (train 14.162s | eval 1.912s)
Steady-state (epochs 2-5): epoch 3.190s | train 2.806s (med 2.815s, 21,384 samples/s) | eval 0.384s (26,078 samples/s)
Best test accuracy:   0.9779 (epoch 5)
Time to 97.50% acc:  epoch 5 | train 14.162s | train+eval 16.075s