import numpy as np
import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
import sys
sys.path.append(r'C:\Program Files\Lumerical\v202\api\python')
import lumapi

# =========================
# USER PARAMETERS
# =========================
extract_percent = 0.4
DT = 1e-10               # time per MAC (100 ps)
SAMPLE_RATE=1.28e12

# =========================
# LOAD TRAINED DATA
# =========================
data = np.load("ann_weights_biases.npz")

input_W1 = data["hidden1"]              # (input_dim, hidden_dim)
W1_W2 = data['hidden2']
W2_output = data['output']
bias_1 = data['bias1']
bias_2 = data['bias2']
bias_output = data['bias_output']
lut_w = data["lut_weights"]       # (V1, V2, w)
lut_in = data["lut_input"]        # (V, cos^2)

# Data for classification
column_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'species']
data = pd.read_csv('D:\subhash\iris.data', names = column_names)

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
y = encoder.fit_transform(y.reshape(-1, 1))

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X)

# initial input
X = X_train



def weight_to_voltage(w, lut_weight):
    idx = np.argmin(np.abs(lut_weight[:, 2] - w))
    return lut_weight[idx, 0], lut_weight[idx, 1]

def input_to_voltage(x, lut_input):
    idx = np.argmin(np.abs(lut_input[:, 1] - x))
    return lut_input[idx, 0]

def input_change_to_lut_values(x):
    idx = np.argmin(np.abs(lut_in[:, 1] - x))
    return lut_in[idx, 1]

def write_pwl(filename,voltages,DT,SAMPLE_RATE = 1.28e12,gap=True,idle_value=0.0):
    """
    Generate a PWL where:
    - Each voltage is held for DT
    - Signal is sampled at solver rate
    - Optional DT gap between signals
    """
    dt_solver = 1.0 / SAMPLE_RATE
    samplesPerDT = int(round(DT * SAMPLE_RATE))

    t = []
    v = []

    current_time = DT  # first signal starts at DT (1e-10)

    for val in voltages:
        # --- Signal ON window ---
        for n in range(samplesPerDT):
            t.append(current_time + n * dt_solver)
            v.append(val)

        current_time += DT

        # --- Gap window ---
        if gap:
            for n in range(samplesPerDT):
                t.append(current_time + n * dt_solver)
                v.append(idle_value)
            current_time += DT

    np.savetxt(
        filename,
        np.column_stack([t, v]),
        fmt="%.6e",
        delimiter="\t"
    )

    # print(f"PWL written: {filename}")
    # print(f"samplesPerDT = {samplesPerDT}")
    # print(f"total time   = {current_time:.3e} s")


def accumulate_from_pwl_signal_extract(pwl_file, num_samples, num_neurons, num_features, DT=1e-10, SAMPLE_RATE=1.28e12, extract_percent=1.0, delay = 1):
    """
    1. Extract ONLY signal windows [(2k+1)DT, (2k+2)DT)
    2. From each window, take extract_percent of samples (centered)
    3. Average -> MAC
    4. Accumulate MACs -> output matrix
    5. Delay coming and i made a delay of 1 Multiplication i.e 1 DT
    """
    data = np.loadtxt(pwl_file)
    

    samplesPerDT = int(round(DT * SAMPLE_RATE))
    time = data[samplesPerDT:, 0]
    signal = data[samplesPerDT:, 1]
    extract_count = int(np.ceil(extract_percent * samplesPerDT))
    l = int(np.ceil(((1 - extract_percent) / 2) * samplesPerDT))

    if l + extract_count > samplesPerDT:
        raise ValueError("Invalid extract_percent")
    total_MACs = num_samples * num_neurons * num_features
    mac_values = []
    for k in range(total_MACs):
        t_start = (2 * k + 1 + delay) * DT
        t_end   = (2 * k + 2 + delay) * DT

        # All samples in this signal window
        mask = (time >= t_start) & (time < t_end)
        window_samples = signal[mask]
        extracted = window_samples[l : l + extract_count]
        mac_val = np.mean(extracted)
        mac_values.append(mac_val)

    mac_values = np.array(mac_values)
    Y = np.zeros((num_samples, num_neurons))
    idx = 0

    for s in range(num_samples):
        for j in range(num_neurons):
            acc = 0.0
            for i in range(num_features):
                acc += mac_values[idx]
                idx += 1
            Y[s, j] = acc

    return Y*2000

def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

weights_matrices = [input_W1, W1_W2, W2_output]
biases = [bias_1, bias_2, bias_output]



meta = []
layer = 1
for weights in weights_matrices:
    print('Simulating Layer:',layer)
    Vin = []
    Vw_pos = []
    Vw_neg = []
    OUT_DIR = f"pwl_files/layer{layer}"
    os.makedirs(OUT_DIR, exist_ok=True)
    num_samples = X.shape[0]
    num_features = weights.shape[0]
    num_neurons = weights.shape[1]
    X_changed = np.zeros((num_samples,num_features))
    TIME_WINDOW = num_samples * num_features * num_neurons * DT * 2 + DT

    for i in range(num_samples):
        for j in range(num_features):
            X_changed[i,j] =input_change_to_lut_values(X[i,j])

    for s in range(num_samples):
        for j in range(num_neurons):
            for i in range(num_features):
                Vin.append(input_to_voltage(X[s, i],lut_in))
                v1, v2 = weight_to_voltage(weights[i, j],lut_w)
                Vw_pos.append(v1)
                Vw_neg.append(v2)
                meta.append((s, j, i))

    Vin = np.array(Vin)
    Vw_pos = np.array(Vw_pos)
    Vw_neg = np.array(Vw_neg)

    write_pwl(f"{OUT_DIR}/input_mzm.pwl", Vin, DT)
    write_pwl(f"{OUT_DIR}/weight_pos_mzm.pwl", Vw_pos, DT)
    write_pwl(f"{OUT_DIR}/weight_neg_mzm.pwl", Vw_neg, DT)

    # =========================
    # LUMERICAL CONNECTION
    # =========================
    intc = lumapi.INTERCONNECT(hide=False)
    intc.load('D:\subhash\layer_1_iris.icp')

    intc.set("time window", TIME_WINDOW)

    intc.select("FROM_PWL_1")
    intc.set("filename", f'pwl_files/layer{layer}/input_mzm.pwl')

    intc.select("FROM_PWL_2")
    intc.set("filename", f'pwl_files/layer{layer}/weight_pos_mzm.pwl')

    intc.select("FROM_PWL_3")
    intc.set("filename", f'pwl_files/layer{layer}/weight_neg_mzm.pwl')

    intc.select("TO_PWL_1")
    intc.set("filename", f'pwl_files//layer{layer}/out.pwl')

    intc.run()
    intc.close()

    # Printing Results
    # print('inputs')
    # print(X_changed)
    # print('weights')
    # print(weights)
    # print('result')
    # print(X_changed@weights)
    X_new = accumulate_from_pwl_signal_extract(f'pwl_files/layer{layer}/out.pwl',num_samples, num_neurons, num_features,extract_percent=extract_percent)
    # print(X_new)
    X = sigmoid(X_new+biases[layer-1])
    print('bias shape:',biases[layer-1].shape)
    layer += 1


def accuracy(X, y):
        predictions = X
        correct_predictions = np.sum(np.argmax(predictions, axis=1) == np.argmax(y, axis=1))
        return correct_predictions / y.shape[0]

print('='*50)
print('Accuracy:',accuracy(X,y))