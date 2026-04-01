import argparse
import torch
from torch import nn
import LoadData as ld
import models
import adan
import util
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


# ==================== 绘图复用函数 ====================
def plot_results(pred_tensor, true_tensor, window_size, features, title, save_path):
    """
    将预测张量和真实张量拼接，并绘制为连续的时间序列图保存。
    """
    total_batches = pred_tensor.shape[1]
    pred_list = []
    true_list = []

    for i in range(0, total_batches, window_size):
        pred_list.append(pred_tensor[:, i, :].cpu().numpy())
        true_list.append(true_tensor[:, i, :].cpu().numpy())

    pred_np = np.concatenate(pred_list, axis=0) * 100
    true_np = np.concatenate(true_list, axis=0) * 100
    time_axis = np.arange(pred_np.shape[0]) * (4.0 / 3600.0)

    feature_names = ['Permanent Magnet (PM)', 'Stator Yoke (SY)', 'Stator Tooth (ST)', 'Stator Winding (SW)']

    fig, axs = plt.subplots(2, 2, figsize=(15, 10), dpi=100)
    fig.suptitle(title, fontsize=18, fontweight='bold')

    for i in range(features):
        row = i // 2
        col = i % 2
        ax = axs[row, col]
        ax.plot(time_axis, true_np[:, i], label='Measurement', color='steelblue', linewidth=2.0)
        ax.plot(time_axis, pred_np[:, i], label='Estimation', color='indianred', linestyle='--', linewidth=1.5)
        ax.set_title(feature_names[i] if i < len(feature_names) else f'Feature {i + 1}', fontsize=14)
        ax.set_xlabel('Time (Hours)', fontsize=12)
        ax.set_ylabel('Temperature (°C)', fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(loc='best', fontsize=11)

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Plot saved successfully to: {save_path}")
    plt.close(fig)


def plot_errors(pred_tensor, true_tensor, window_size, features, title, save_path):
    """
    计算并绘制预测误差随时间的变化
    """
    total_batches = pred_tensor.shape[1]
    pred_list = []
    true_list = []

    for i in range(0, total_batches, window_size):
        pred_list.append(pred_tensor[:, i, :].cpu().numpy())
        true_list.append(true_tensor[:, i, :].cpu().numpy())

    pred_np = np.concatenate(pred_list, axis=0) * 100
    true_np = np.concatenate(true_list, axis=0) * 100
    
    # 计算误差 (预测值 - 真实值)
    error_np = pred_np - true_np
    time_axis = np.arange(error_np.shape[0]) * (4.0 / 3600.0)

    feature_names = ['Permanent Magnet (PM)', 'Stator Yoke (SY)', 'Stator Tooth (ST)', 'Stator Winding (SW)']

    fig, axs = plt.subplots(2, 2, figsize=(15, 10), dpi=100)
    fig.suptitle(title, fontsize=18, fontweight='bold')

    for i in range(features):
        row = i // 2
        col = i % 2
        ax = axs[row, col]
        ax.plot(time_axis, error_np[:, i], label='Error (Estimation - Measurement)', color='darkorange', linewidth=1.5)
        ax.axhline(y=0, color='black', linestyle='--', linewidth=1.2, alpha=0.8) 
        ax.set_title(feature_names[i] if i < len(feature_names) else f'Feature {i + 1}', fontsize=14)
        ax.set_xlabel('Time (Hours)', fontsize=12)
        ax.set_ylabel('Error (°C)', fontsize=12)
        ax.grid(True, linestyle=':', alpha=0.7)
        ax.legend(loc='best', fontsize=11)

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Error plot saved successfully to: {save_path}")
    plt.close(fig)


def plot_torque_speed(u_tensor, window_size, title, save_path):
    """
    绘制转速 n 与转矩 T 的连续时间序列（与温度连续图保持相同“拼接方式”和横坐标）。

    Args:
        u_tensor (tensor): seq_len * batch_size * 2
            - u_tensor[..., 0] = motor_speed（已按 LoadData.py 归一化）
            - u_tensor[..., 1] = torque（已按 LoadData.py 归一化）
        window_size (int): 用于跳采样 batch 维度（与 predict_window 一致可避免窗口重叠）
    """
    total_batches = u_tensor.shape[1]
    u_list = []
    for i in range(0, total_batches, window_size):
        u_list.append(u_tensor[:, i, :].cpu().numpy())

    u_np = np.concatenate(u_list, axis=0)
    time_axis = np.arange(u_np.shape[0]) * (4.0 / 3600.0)

    speed_np = u_np[:, 0]
    torque_np = u_np[:, 1]

    fig, axs = plt.subplots(2, 1, figsize=(15, 8), dpi=100, sharex=True)
    fig.suptitle(title, fontsize=18, fontweight='bold')

    axs[0].plot(time_axis, speed_np, color='slateblue', linewidth=1.6)
    axs[0].set_title('Motor Speed n (normalized)', fontsize=14)
    axs[0].set_ylabel('n (norm.)', fontsize=12)
    axs[0].grid(True, linestyle=':', alpha=0.7)

    axs[1].plot(time_axis, torque_np, color='seagreen', linewidth=1.6)
    axs[1].set_title('Torque T (normalized)', fontsize=14)
    axs[1].set_xlabel('Time (Hours)', fontsize=12)
    axs[1].set_ylabel('T (norm.)', fontsize=12)
    axs[1].grid(True, linestyle=':', alpha=0.7)

    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Torque/Speed plot saved successfully to: {save_path}")
    plt.close(fig)


def plot_decoupling(true_tensor, state_trans_tensor, ctrl_input_tensor, window_size, features, save_path):
    """
    绘制隐藏状态与控制输入的解耦结果图 (复现原图风格)
    """
    total_batches = true_tensor.shape[1]
    true_list, state_list, ctrl_list = [], [], []

    for i in range(0, total_batches, window_size):
        true_list.append(true_tensor[:, i, :].cpu().numpy())
        state_list.append(state_trans_tensor[:, i, :].cpu().numpy())
        ctrl_list.append(ctrl_input_tensor[:, i, :].cpu().numpy())

    # 乘以100还原温度真实值
    true_np = np.concatenate(true_list, axis=0) * 100
    state_np = np.concatenate(state_list, axis=0) * 100
    ctrl_np = np.concatenate(ctrl_list, axis=0) * 100
    
    time_axis = np.arange(true_np.shape[0]) * (4.0 / 3600.0)

    # 对应图中的标题 (包含 LaTeX 公式格式)
    feature_names = [r'$\theta_{PM}$', r'$\theta_{SY}$', r'$\theta_{ST}$', r'$\theta_{SW}$']

    # 创建 1行4列 的画布
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), dpi=150)
    
    # 颜色选取尽量贴近原图
    color_true = '#2b7bba'  # 蓝色
    color_state = '#c85a5a' # 红色
    color_ctrl = '#52b788'  # 绿色

    for i in range(features):
        ax = axs[i]
        # 绘制三条线
        ax.plot(time_axis, true_np[:, i], label=r'Measurement' + '\n' + r'$y_t$', color=color_true, linewidth=1.5)
        ax.plot(time_axis, state_np[:, i], label=r'State transition' + '\n' + r'$CAx_{t-1}$', color=color_state, linewidth=1.5)
        ax.plot(time_axis, ctrl_np[:, i], label=r'Control input' + '\n' + r'$Cf_u(u_t)$', color=color_ctrl, linewidth=1.5)
        
        ax.set_title(feature_names[i], fontsize=16)
        ax.set_xlabel('Time/ h', fontsize=12)
        
        # 只在最左侧图显示 Y 轴标签
        if i == 0:
            ax.set_ylabel('Temperature/ °C', fontsize=12)
            
        ax.grid(True, linestyle='-', alpha=0.6)
        ax.set_xlim([0, max(time_axis)])

    # 提取图例并统一放置在最右侧外部
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='center right', bbox_to_anchor=(1.12, 0.5), 
               frameon=True, facecolor='#f0f0f0', edgecolor='none', 
               fontsize=11, labelspacing=1.2, handlelength=2.5)

    plt.tight_layout()
    # 调整右侧边距给图例留出空间
    plt.subplots_adjust(right=0.98) 
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"Decoupling plot saved to: {save_path}")
    plt.close(fig)

# ============================================================

def Train(arguments):
    util.seed_torch(arguments.seed)

    # DataSet
    train, valid, test = ld.loadData(windows=arguments.estimate_window + arguments.predict_window,
                                     samples=arguments.train_samples, down=arguments.down_rate)
    train, valid, test = util.to_tensor(train).to(device), util.to_tensor(valid).to(device), \
        util.to_tensor(test).to(device)
    print("Dataset Shapes:", train.shape, valid.shape, test.shape)

    # ------------------------------
    # Control 维度自适应（重要！）
    # data 的最后一维 = [control特征..., target温度...]
    # 其中 target 维度由 --features 指定（默认 4 个温度节点）
    # 因此 control_dim 可以从数据自动推断，避免特征工程增维后手动修改 --control。
    # ------------------------------
    inferred_control = int(train.shape[-1] - arguments.features)
    if inferred_control <= 0:
        raise ValueError(
            f'无法从数据推断 control_dim：train.shape[-1]={train.shape[-1]}, features={arguments.features}'
        )
    if arguments.control != inferred_control:
        print(f'[Info] control_dim 与数据不一致，已自动修正: {arguments.control} -> {inferred_control}')
        arguments.control = inferred_control

    train_true = train[:, arguments.estimate_window:, arguments.control:].permute(1, 0, 2)
    valid_true = valid[:, arguments.estimate_window:, arguments.control:].permute(1, 0, 2)
    test_true = test[:, arguments.estimate_window:, arguments.control:].permute(1, 0, 2)

    train_loader = ld.loader(train, arguments.estimate_window, arguments.batch, arguments.control,
                             num_workers=arguments.num_workers)

    # Init the structured linear neural dynamics model
    dynamic = models.Dynamic(
        arguments.control, arguments.estimate_window, arguments.hidden_size, arguments.features,
        arguments.n_layers, arguments.model,
        perron_lambda_min=arguments.perron_lambda_min, perron_lambda_max=arguments.perron_lambda_max
    ).to(device)
    print(f'Total parameters of {arguments.model} is {util.get_parameters(dynamic)}')

    # Train
    SMAE = nn.SmoothL1Loss()
    MSE = nn.MSELoss()
    if arguments.train:
        optimizer = adan.Adan(
            dynamic.parameters(),
            lr=arguments.lr,
            weight_decay=arguments.weight_decay,
            max_grad_norm=arguments.max_grad_norm
        )
        early_stop = util.EarlyStopping(
            patience=arguments.patience, cold=3,
            path=f'checkpoints/{arguments.model}.pth',
            use_mse=arguments.save_by_mse
        )
        for epoch in range(arguments.epochs):
            dynamic.train()
            epoch_r, epoch_p, n_batches = 0.0, 0.0, 0
            for step, (oc, data, label) in enumerate(train_loader):
                label = label.permute(1, 0, 2)
                # 【修改点 1】: 接收 4 个返回值，丢弃后两个
                output, hidden_states, _, _ = dynamic(data.permute(1, 0, 2), oc.permute(1, 0, 2))
                
                r_loss = SMAE(label, output)
                p_loss = SMAE(torch.abs(hidden_states[:-1, :, :]), torch.abs(hidden_states[1:, :, :]))
                loss = r_loss + arguments.p_loss_weight * p_loss
                
                optimizer.zero_grad()
                loss.backward()
                if arguments.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(dynamic.parameters(), arguments.max_grad_norm)
                optimizer.step()
                epoch_r += util.to_numpy(r_loss)
                epoch_p += util.to_numpy(p_loss)
                n_batches += 1

            # Valid
            dynamic.eval()
            with torch.no_grad():
                # 【修改点 2】: 接收 4 个返回值，丢弃后三个
                val_o, _, _, _ = dynamic(valid[:, 0:arguments.estimate_window, arguments.control:].permute(1, 0, 2),
                                         valid[:, arguments.estimate_window:, 0:arguments.control].permute(1, 0, 2))
                val_loss = SMAE(100 * val_o, 100 * valid_true)
                valid_MSE = MSE(100 * val_o, 100 * valid_true)
            early_stop(util.to_numpy(val_loss), dynamic, optimizer, val_mse=util.to_numpy(valid_MSE))
            dynamic.train()

            if epoch % arguments.print_rate == 0:
                avg_r = epoch_r / max(n_batches, 1)
                avg_p = epoch_p / max(n_batches, 1)
                print('epoch:%-5d train_loss: %-12.3e smooth_loss: %-12.3e valid_MSE: %-9.3f lr: %.1e' %
                      (epoch, avg_r, avg_p, util.to_numpy(valid_MSE), optimizer.param_groups[0]['lr']))
            if early_stop.early_stop:
                break

    # Test & Visualization
    if arguments.predict:
        dynamic.load_state_dict(torch.load(f'./checkpoints/{arguments.model}.pth'))
        dynamic.eval()

        with torch.no_grad():
            # ================= 测试集评估 =================
            test_pred, _, test_state_trans, test_ctrl_input = dynamic(
                test[:, 0:arguments.estimate_window, arguments.control:].permute(1, 0, 2),
                test[:, arguments.estimate_window:, 0:arguments.control].permute(1, 0, 2)
            )
            # 1. 整体平均 MSE
            test_loss = MSE(100 * test_pred, 100 * test_true)
            # 2. 四个指标单独的 MSE (在 seq_len 和 batch 维度上求均值)
            test_mse_features = torch.mean((100 * test_pred - 100 * test_true)**2, dim=(0, 1))
            
            print('\n' + '='*40)
            print('Test Loss (Average MSE): %.5f' % test_loss)
            print('Test MSE per feature:')
            print('  - PM (Permanent Magnet): %.5f' % test_mse_features[0])
            print('  - SY (Stator Yoke):      %.5f' % test_mse_features[1])
            print('  - ST (Stator Tooth):     %.5f' % test_mse_features[2])
            print('  - SW (Stator Winding):   %.5f' % test_mse_features[3])
            print('='*40)

            # ================= 训练集评估 =================
            train_pred, _, train_state_trans, train_ctrl_input = dynamic(
                train[:, 0:arguments.estimate_window, arguments.control:].permute(1, 0, 2),
                train[:, arguments.estimate_window:, 0:arguments.control].permute(1, 0, 2)
            )
            # 1. 整体平均 MSE
            train_loss = MSE(100 * train_pred, 100 * train_true)
            # 2. 四个指标单独的 MSE
            train_mse_features = torch.mean((100 * train_pred - 100 * train_true)**2, dim=(0, 1))
            
            print('\n' + '='*40)
            print('Train Loss (Average MSE): %.5f' % train_loss)
            print('Train MSE per feature:')
            print('  - PM (Permanent Magnet): %.5f' % train_mse_features[0])
            print('  - SY (Stator Yoke):      %.5f' % train_mse_features[1])
            print('  - ST (Stator Tooth):     %.5f' % train_mse_features[2])
            print('  - SW (Stator Winding):   %.5f' % train_mse_features[3])
            print('='*40 + '\n')

        print("Drawing and saving continuous temperature plots...")
        plot_results(train_pred, train_true, arguments.predict_window, arguments.features,
                     title=f'Continuous Temperature Estimation - TRAIN SET ({arguments.model.upper()} Model)',
                     save_path=f'./checkpoints/{arguments.model}_TRAIN_continuous_plot.png')
        plot_results(test_pred, test_true, arguments.predict_window, arguments.features,
                     title=f'Continuous Temperature Estimation - TEST SET ({arguments.model.upper()} Model)',
                     save_path=f'./checkpoints/{arguments.model}_TEST_continuous_plot.png')
                     
        print("Drawing and saving continuous error plots...")
        plot_errors(train_pred, train_true, arguments.predict_window, arguments.features,
                     title=f'Estimation Error - TRAIN SET ({arguments.model.upper()} Model)',
                     save_path=f'./checkpoints/{arguments.model}_TRAIN_error_plot.png')
        plot_errors(test_pred, test_true, arguments.predict_window, arguments.features,
                     title=f'Estimation Error - TEST SET ({arguments.model.upper()} Model)',
                     save_path=f'./checkpoints/{arguments.model}_TEST_error_plot.png')

        # ================= 控制输入可视化：转速 n / 转矩 T =================
        # 注意：这里的索引顺序必须与 LoadData.py 中 input_cols 保持一致
        # input_cols = ['ambient','coolant','u_d','u_q','motor_speed','torque','i_d','i_q','i_s','u_s','i_s_square']
        speed_idx_in_control = 4
        torque_idx_in_control = 5
        if arguments.control > torque_idx_in_control:
            train_u_nt = train[:, arguments.estimate_window:, [speed_idx_in_control, torque_idx_in_control]].permute(1, 0, 2)
            test_u_nt = test[:, arguments.estimate_window:, [speed_idx_in_control, torque_idx_in_control]].permute(1, 0, 2)
            print("Drawing and saving torque/speed plots...")
            plot_torque_speed(train_u_nt, arguments.predict_window,
                              title=f'Torque/Speed (u_t) - TRAIN SET ({arguments.model.upper()} Model)',
                              save_path=f'./checkpoints/{arguments.model}_TRAIN_torque_speed.png')
            plot_torque_speed(test_u_nt, arguments.predict_window,
                              title=f'Torque/Speed (u_t) - TEST SET ({arguments.model.upper()} Model)',
                              save_path=f'./checkpoints/{arguments.model}_TEST_torque_speed.png')
        else:
            print(f"[Warn] control_dim={arguments.control} 过小，无法绘制 motor_speed/torque（需要至少 6 维控制输入）")
                     
        # 【修改点 5】: 调用解耦绘图函数
        print("Drawing and saving decoupling plots...")
        plot_decoupling(test_true, test_state_trans, test_ctrl_input, arguments.predict_window, arguments.features,
                        save_path=f'./checkpoints/{arguments.model}_TEST_decoupling.png')
        plot_decoupling(train_true, train_state_trans, train_ctrl_input, arguments.predict_window, arguments.features,
                        save_path=f'./checkpoints/{arguments.model}_TRAIN_decoupling.png')
                     
        print("All plots have been saved successfully!")


parser = argparse.ArgumentParser(description='Train configs (optimized)')
parser.add_argument('--seed', type=int, default=2024, help='Random seed')
parser.add_argument('--down_rate', type=int, default=8, help='Down sample rate')
parser.add_argument('--estimate_window', type=int, default=16, help='Seq_len for estimate the h0')
parser.add_argument('--predict_window', type=int, default=128, help='Seq_len for predict')
parser.add_argument('--train_samples', type=int, default=30000, help='Nums of the train samples')
parser.add_argument('--control', type=int, default=10, help='The control input dimension')
parser.add_argument('--print_rate', type=int, default=1, help='The rate of printing')
parser.add_argument('--features', type=int, default=4, help='The output dimension')
parser.add_argument('--hidden_size', type=int, default=48, help='Hidden_size of each hidden layer')
parser.add_argument('--batch', type=int, default=1024, help='Batch size for training process')
parser.add_argument('--epochs', type=int, default=5000, help='Max epoch for training process')
parser.add_argument('--n_layers', type=int, default=3, help='Nums of layers for MLP')
parser.add_argument('--model', type=str, default='perron', choices=['perron', 'linear'])
parser.add_argument('--train', type=bool, default=True, help='Train or just load the checkpoint for testing')
parser.add_argument('--predict', type=bool, default=True, help='Whether to evaluate on the test set?')
parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
parser.add_argument('--weight_decay', type=float, default=0.0, help='L2 weight decay for Adan (0=与原版一致)')
parser.add_argument('--max_grad_norm', type=float, default=0.0, help='Gradient clip norm (0=关闭，与原版一致)')
parser.add_argument('--p_loss_weight', type=float, default=0.1, help='Weight of physics-informed smoothness loss')
parser.add_argument('--patience', type=int, default=100, help='Early stopping patience (epochs)')
parser.add_argument('--save_by_mse', type=bool, default=False, help='False=按验证Smooth L1保存最佳(与原版一致)，True=按验证MSE')
parser.add_argument('--num_workers', type=int, default=0, help='DataLoader num_workers (0 for Windows stability)')
parser.add_argument('--perron_lambda_min', type=float, default=0.1, help='Perron state matrix min eigenvalue')
parser.add_argument('--perron_lambda_max', type=float, default=0.9999, help='Perron state matrix max eigenvalue')

if __name__ == '__main__':
    args = parser.parse_args()
    Train(arguments=args)
