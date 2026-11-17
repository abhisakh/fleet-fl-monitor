# Federated fleet predictive maintenance: human-approved monitoring layer

Aim: build and test a monitoring layer for federated training that detects faulty or drifting fleets, records the evidence behind each decision, and requires human approval, evaluated on injected faults with known causes.

Status: planning. No results yet.

- Plan, goals, references and stepwise tests: `design.md`
- Claims and their status: `docs/claims_register.md`
- Data sources and licences: `data/README.md`

Nothing in this repository claims encryption, standards compliance or proven commercial demand.
![alt text](graph.png)

![alt text](image_a5be3e7b.jpg)

# How the 1D-CNN Predicts Remaining Useful Life (RUL)

This model takes a 30-cycle window of 14 sensor readings and outputs a single normalized Remaining Useful Life (RUL) score between 0 and 1. Across all layers, the network contains 135,585 trainable parameters—small enough (~530 KB) to transmit quickly during federated learning rounds.

![alt text](graph-1.png)

#  Stage 1 & 2: Input Preparation & Transpose (30 × 14 → 14 × 30)

• Raw Input (30 × 14): Each sample contains 30 consecutive engine cycles (rows) across 14 active sensors (columns).
• Axis Flip (x.transpose(1, 2)): PyTorch's Conv1d always slides horizontally across the last dimension. Flipping the matrix into 14 × 30 places sensors on the rows and time steps along the columns so the filters scan across time.


# Stage 3: First 1D Convolution (14 × 30 → 32 × 30)

This layer uses 32 independent filters of width kernel=5 to detect short-term degradation patterns across all 14 sensors simultaneously.
![alt text](<graph (1).png>)
1. Zero-Padding (14 × 30 → 14 × 34): Adding padding = kernel // 2 = 2 places 2 columns of zeros on both ends so the 5-step window can center on every single step from 1 to 30:
Output Length=30+2(2)-5+1=30
2. Sliding Dot Product (1 × 30 per filter): Each filter is a 14 × 5 grid of learned weights (70 weights). At each stop, it multiplies all 70 overlapping values and sums them into 1 number, producing one 1 × 30 row across 30 stops.
3. 32 Parallel Filters + ReLU (32 × 30): Running 32 separate filters produces 32 rows (32 × 30). ReLU (max(0, x)) turns negative scores to 0 so only active pattern matches pass forward.
4. Parameter Calculation:
Parameter Calculation:
(32 filters x  14 input channels x 5 kernals) = 2,272 parameters


# Stage 4: Second 1D Convolution (32 × 30 → 64 × 30)

The second layer repeats the exact same padded sliding operation on the 32 × 30 feature map using 64 deeper filters (each of size 32 × 5):
• Wider Context: Because each step in Stage 3 already summarized 5 raw cycles, sliding another kernel=5 filter over them captures trends spanning 9 raw cycles.
• Parameter Calculation:
64 filters x 32 input channels x 5 kernel + 64 biases = 10,304 parameters


# Stage 5, 6 & 7: Flatten, Dense Head & RUL Scaling

Instead of pooling (which erases when a spike occurred), the model flattens the entire 64 × 30 table so the regression head can weight late-window degradation more heavily.
![alt text](<graph (2).png>)

1. Flatten (64 × 30 → 1,920): Unrolls the 2D feature map row-by-row into a single 1D vector of 1,920 numbers (0 parameters).
2. Hidden Linear (1,920 → 64): Connects all 1,920 temporal features to 64 hidden neurons followed by ReLU:
1,920 inputs x 64 nodes + 64 biases = 122,944 parameters
3. Output Linear & Scaling (64 → 1): Combines the 64 hidden values into one normalized scalar y in (64 × 1 + 1 = 65 parameters). During training, y is compared against True RUL / 125.0 from the RUL label file; during inference, multiplying y x 125.0 converts it back into engine cycles.


| Layer | Operation | Input Shape | Output Shape | Weight & Bias Calculation | Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Transpose** | `x.transpose(1, 2)` | `(B, 30, 14)` | `(B, 14, 30)` | — | `0` |
| **Conv 1** | `Conv1d(14, 32, k=5, p=2)` + `ReLU` | `(B, 14, 30)` | `(B, 32, 30)` | `(32 × 14 × 5) + 32` | `2,272` |
| **Conv 2** | `Conv1d(32, 64, k=5, p=2)` + `ReLU` | `(B, 32, 30)` | `(B, 64, 30)` | `(64 × 32 × 5) + 64` | `10,304` |
| **Flatten** | `nn.Flatten()` | `(B, 64, 30)` | `(B, 1920)` | — | `0` |
| **Hidden** | `Linear(1920, 64)` + `ReLU` | `(B, 1920)` | `(B, 64)` | `(1920 × 64) + 64` | `122,944` |
| **Output** | `Linear(64, 1)` + `squeeze(1)` | `(B, 64)` | `(B,)` | `(64 × 1) + 1` | `65` |
| **Total** | **Full `CNN1D` Model** | `(B, 30, 14)` | `(B,)` | `2,272 + 10,304 + 122,944 + 65` | **`135,585`** |

<img width="1408" height="768" alt="Gemini_Generated_Image_m52t1lm52t1lm52t" src="https://github.com/user-attachments/assets/ed4ec2b0-efab-4922-abf1-eeb248dd9b32" />
<img width="1408" height="768" alt="Gemini_Generated_Image_2uy6ab2uy6ab2uy6" src="https://github.com/user-attachments/assets/b3aaf424-eb97-4bd3-b834-728b9c3dc0ad" />
<img width="1408" height="768" alt="Gemini_Generated_Image_t8t9cxt8t9cxt8t9" src="https://github.com/user-attachments/assets/984798f9-53d6-414d-acee-f86915f10411" />
<img width="1408" height="768" alt="Gemini_Generated_Image_ijvnhgijvnhgijvn" src="https://github.com/user-attachments/assets/92b56dc2-7a85-4255-b0b0-0dcebb584063" />







