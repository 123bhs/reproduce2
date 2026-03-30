import numpy as np
import pandas as pd
import torch


def loadData(windows, samples, down):
    data = pd.read_csv('./Data/measures_v2.csv')
    # ==============================
    # 控制输入 u_t 的特征定义（按顺序拼接）
    # - 保留原始线性特征：避免丢失符号信息（如弱磁区 i_d 的正负）
    # - 分步做特征工程：当前仅新增“电流平方”（铜耗代理）这一维，逐步验证收益
    # ==============================
    input_cols = [
        # 原始线性特征（边界/电参/机械量）
        'ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'torque', 'i_d', 'i_q',
        # 由电流/电压矢量幅值构造的基础代理（原项目已有）
        'i_s', 'u_s',
        # -------- 新增：物理损耗代理特征（Feature Engineering）--------
        'i_s_square',              # 铜耗代理：i_d^2 + i_q^2  (≈ I^2)
    ]
    target_cols = ['pm', 'stator_yoke', 'stator_tooth', 'stator_winding']
    # 温度类特征：统一按 100°C 缩放
    temperature_cols = target_cols + ['ambient', 'coolant']
    val_profiles = [58]
    test_profiles = [65, 72]
    train_profiles = [p for p in data.profile_id.unique() if p not in val_profiles + test_profiles]
    new_cols = ['profile_id'] + input_cols + target_cols

    # ------------------------------
    # extra feats (FE): 显式构造物理代理特征
    # 说明：先在“原始量纲”上构造代理特征，再统一做归一化。
    # ------------------------------
    extra_feats = {}
    required_cols = {'profile_id'} | set(target_cols) | {'ambient', 'coolant', 'u_d', 'u_q', 'motor_speed', 'torque', 'i_d', 'i_q'}
    missing = sorted(required_cols - set(data.columns.tolist()))
    if missing:
        raise ValueError(f'./Data/measures_v2.csv 缺少必要列: {missing}')

    if {'i_d', 'i_q', 'u_d', 'u_q'}.issubset(set(data.columns.tolist())):
        # 电流/电压矢量幅值（基础代理，便于下游建模）
        extra_feats.update({
            'i_s': lambda x: np.sqrt((x['i_d'] ** 2 + x['i_q'] ** 2)),
            'u_s': lambda x: np.sqrt((x['u_d'] ** 2 + x['u_q'] ** 2)),
            # 1) 铜耗代理：I^2（铜损 ~ I^2 * R）
            #    这里显式写成 i_s 的平方，更贴近物理含义：i_s^2 = i_d^2 + i_q^2
            'i_s_square': lambda x: (x['i_s'] ** 2),
        })

    data = data.assign(**extra_feats)

    # ------------------------------
    # Normalized
    # - 温度类统一按 100°C 缩放
    # - 其它非温度特征按列最大绝对值归一化到 [-1, 1]
    # ------------------------------
    temperature_scale = 100  # in deg C
    non_temperature_cols = [c for c in data if c not in temperature_cols + ['profile_id']]
    data.loc[:, temperature_cols] /= temperature_scale
    non_temperature_scale = data.loc[:, non_temperature_cols].abs().max(axis=0)
    # 避免出现除以 0 导致 NaN（例如某些特征在全数据范围内恒为 0）
    non_temperature_scale = non_temperature_scale.replace(0, 1.0)
    data.loc[:, non_temperature_cols] /= non_temperature_scale

    data = data[new_cols]

    train = data[data['profile_id'].isin(train_profiles)]
    valid = data[data['profile_id'].isin(val_profiles)]
    test = data[data['profile_id'].isin(test_profiles)]
    train = arr2seq(train, windows, down)
    valid = arr2seq(valid, windows, down)
    test = arr2seq(test, windows, down)
    if samples < train.shape[0]:
        random_rows = np.random.choice(train.shape[0], size=int(samples), replace=False)
        train = train[random_rows]
    return train, valid, test


# Downsample
def MeanDown(array, down):
    n = array.shape[0]
    merge = []
    i = 0
    while n - i > down:
        temp = np.mean(array[i:i + down, :], axis=0)
        merge.append(temp)
        i += down
    if i != n - 1:
        merge.append(np.mean(array[i:, :], axis=0))
    return np.array(merge)


def arr2seq(data, seqlen, down):
    profiles = [p for p in data.profile_id.unique()]
    arr = []
    for index in profiles:
        temp = data[data['profile_id'] == index].to_numpy()
        down_samples = MeanDown(temp, down)
        arr.append(down_samples)
    ret = []
    for profile in arr:
        if profile.shape[0] > seqlen:
            for i in range(profile.shape[0] - seqlen):
                ret.append(profile[i:i + seqlen, 1:])
        else:
            continue
    return np.array(ret)


def loader(data, e_window, batch_size, control_dim, num_workers=0):
    # dataset: control, estimate input, label
    dataset = torch.utils.data.TensorDataset(data[:, e_window:, 0:control_dim],
                                             data[:, 0:e_window, control_dim:],
                                             data[:, e_window:, control_dim:])
    Loader = torch.utils.data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers
    )
    return Loader
