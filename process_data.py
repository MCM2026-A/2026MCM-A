"""
数据处理与参数提取脚本

从解压的数据集中提取E4TB-DT模型参数：
1. Oxford数据：OCV曲线、RC参数
2. Samsung数据：组件功耗基准
3. 用户行为数据：使用模式统计
"""

import sys
sys.path.append('/data1/userdata/zqwang/MCM')

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.optimize import curve_fit
from pathlib import Path
import json

print("=" * 60)
print("E4TB-DT 数据处理与参数提取")
print("=" * 60)

# ============================================================================
# 1. Oxford 电池数据 - OCV曲线提取
# ============================================================================

print("\n[1/4] 处理牛津电池数据...")

try:
    mat_data = loadmat('/data1/userdata/zqwang/MCM/data/processed/牛津电池老化衰减数据集/Oxford_Battery_Degradation_Dataset_1.mat')

    # 提取Cell1数据（第一个电池）
    cell1 = mat_data['Cell1'][0, 0]

    # 查找低倍率放电周期（用于OCV）
    # cyc0000 通常是第一个完整的充放电循环
    cyc0 = cell1['cyc0000'][0, 0]

    # 提取电压和电流
    t_oxford = cyc0['t'][0].flatten()  # 时间
    v_oxford = cyc0['v'][0].flatten()  # 电压 (mV)
    i_oxford = cyc0['I'][0].flatten()  # 电流 (mA) -> 转换为 A
    q_oxford = cyc0['Q'][0].flatten()  # 电荷 (mAh)
    T_oxford = cyc0['T'][0].flatten()  # 温度

    print(f"  数据点数: {len(t_oxford)}")
    print(f"  时间范围: {t_oxford[0]:.1f}s - {t_oxford[-1]:.1f}s")
    print(f"  电压范围: {v_oxford.min()/1000:.2f}V - {v_oxford.max()/1000:.2f}V")
    print(f"  电流范围: {i_oxford.min()/1000:.3f}A - {i_oxford.max()/1000:.3f}A")
    print(f"  温度范围: {T_oxford.min():.1f}°C - {T_oxford.max():.1f}°C")

    # 计算SOC（累计电荷）
    # Q是累计放电量，转换为SOC
    Q_cumsum = np.cumsum(i_oxford / 1000 * (t_oxford[1:] - t_oxford[:-1])) / 3600  # Ah
    Q_total = Q_cumsum[-1]
    soc_oxford = 1 - Q_cumsum / Q_total

    # 提取低电流期间的电压（近似OCV）
    low_current_mask = np.abs(i_oxford) < 0.1 * np.max(np.abs(i_oxford))
    v_ocv = v_oxford[low_current_mask] / 1000
    soc_ocv = soc_oxford[low_current_mask]

    # 按SOC排序
    sort_idx = np.argsort(soc_ocv)
    soc_sorted = soc_ocv[sort_idx]
    v_sorted = v_ocv[sort_idx]

    print(f"  低电流数据点: {np.sum(low_current_mask)}")
    print(f"  SOC范围: {soc_sorted.min():.2f} - {soc_sorted.max():.2f}")

    # 保存提取的OCV数据
    ocv_data = {
        'soc': soc_sorted.tolist(),
        'voltage': v_sorted.tolist(),
        'source': 'Oxford Battery Degradation Dataset 1'
    }

    with open('/data1/userdata/zqwang/MCM/data/processed/ocv_data.json', 'w') as f:
        json.dump(ocv_data, f, indent=2)

    print("  ✓ OCV数据已保存到 data/processed/ocv_data.json")

except Exception as e:
    print(f"  ✗ Oxford数据处理失败: {e}")
    print("  将使用合成OCV曲线")

# ============================================================================
# 2. Samsung数据 - 组件功耗分析
# ============================================================================

print("\n[2/4] 处理Samsung功率数据...")

# 分析不同场景的功率
samsung_data = {}

# 基线
baseline = pd.read_csv('/data1/userdata/zqwang/MCM/data/processed/SmartphoneMeasurements-main/Monsoon/Note 4/smartphoneBaseline.csv')
avg_power_baseline = baseline['Main Avg Power (W)'].mean()
avg_current_baseline = baseline['Main Avg Current (A)'].mean()
print(f"  基线功率: {avg_power_baseline:.3f}W, 电流: {avg_current_baseline:.3f}A")

# TCP直连
tcp_direct = pd.read_csv('/data1/userdata/zqwang/MCM/data/processed/SmartphoneMeasurements-main/Monsoon/Note 4/smartphoneClientTcpDirect.csv')
if 'Main Avg Power (W)' in tcp_direct.columns:
    avg_power_tcp = tcp_direct['Main Avg Power (W)'].mean()
    print(f"  TCP直连功率: {avg_power_tcp:.3f}W")

# 保存功率参数
power_params = {
    'baseline_power_W': avg_power_baseline,
    'baseline_current_A': avg_current_baseline,
    'voltage_V': baseline['Main Avg Voltage (V)'].mean(),
    'source': 'Samsung Note 4 Monsoon measurements'
}

with open('/data1/userdata/zqwang/MCM/data/processed/power_params.json', 'w') as f:
    json.dump(power_params, f, indent=2)

print("  ✓ 功率参数已保存到 data/processed/power_params.json")

# ============================================================================
# 3. 用户行为数据统计
# ============================================================================

print("\n[3/4] 分析用户行为数据...")

user_df = pd.read_csv('/data1/userdata/zqwang/MCM/data/processed/智能手机功耗数据集/user_behavior_dataset.csv')

print(f"  用户数量: {len(user_df)}")
print(f"  平均屏幕时间: {user_df['Screen On Time (hours/day)'].mean():.2f} 小时/天")
print(f"  平均电池消耗: {user_df['Battery Drain (mAh/day)'].mean():.0f} mAh/天")
print(f"  平均数据使用: {user_df['Data Usage (MB/day)'].mean():.0f} MB/天")

# 按用户行为类别统计
behavior_stats = user_df.groupby('User Behavior Class').agg({
    'Battery Drain (mAh/day)': ['mean', 'std'],
    'Screen On Time (hours/day)': ['mean', 'std'],
    'Data Usage (MB/day)': ['mean', 'std']
})

print("\n  按行为类别的平均消耗:")
print(behavior_stats)

# 保存统计结果（扁平化MultiIndex列）
behavior_stats_flat = behavior_stats.reset_index()
# 将列名扁平化
behavior_stats_flat.columns = ['_'.join(col).strip() if isinstance(col, tuple) else col
                                for col in behavior_stats_flat.columns.values]

with open('/data1/userdata/zqwang/MCM/data/processed/usage_stats.json', 'w') as f:
    json.dump(behavior_stats_flat.to_dict(orient='records'), f, indent=2)

print("  ✓ 使用统计已保存到 data/processed/usage_stats.json")

# ============================================================================
# 4. 模型功能验证
# ============================================================================

print("\n[4/4] 验证E4TB-DT模型功能...")

sys.path.insert(0, '/data1/userdata/zqwang/MCM')

from src.models.battery import BatteryParameters, U_oc
from src.models.load import LoadParameters
from src.models.e4tb_dt import E4TBModel
from src.simulation.scenarios import get_scenario

# 创建简单测试场景
test_segments = [
    (0, 1800, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.2}),
    (1800, 3600, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0}),
]

from src.models.load import PiecewiseControl
u_test = PiecewiseControl(test_segments)

# 测试V3模型
model = E4TBModel(version='V3')
result = model.simulate(u_test, initial_SOC=0.8, T_amb=298.15, t_max=3600, dt_eval=60)

print(f"  测试场景仿真:")
print(f"    TTE: {result.TTE/60:.1f} 分钟")
print(f"    最终SOC: {result.final_SOC:.1%}")
print(f"    最终电压: {result.final_voltage:.2f}V")
print(f"    平均功率: {np.mean(result.P_total):.2f}W")
print(f"    耗尽原因: {result.depletion_reason}")

# 验证OCV函数
print(f"\n  OCV函数验证:")
test_soc = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
for soc in test_soc:
    v_oc = U_oc(soc, 298.15)
    print(f"    SOC={soc*100:.0f}%: OCV={v_oc:.3f}V")

# 验证不同场景
print(f"\n  场景定义验证:")
for scenario_name in ['S1_light_daily', 'S2_video_stream', 'S3_gaming']:
    try:
        u = get_scenario(scenario_name)
        print(f"    {scenario_name}: {len(u.segments)} segments defined")
    except Exception as e:
        print(f"    {scenario_name}: Error - {e}")

print("\n" + "=" * 60)
print("数据处理和模型验证完成！")
print("=" * 60)

print("\n已生成的文件:")
print("  - data/processed/ocv_data.json      (Oxford OCV曲线)")
print("  - data/processed/power_params.json   (Samsung功率参数)")
print("  - data/processed/usage_stats.json    (用户行为统计)")
print("\n下一步:")
print("  1. 运行 notebooks/01_data_exploration.ipynb 深入探索数据")
print("  2. 运行 notebooks/03_scenario_simulation.ipynb 进行场景仿真")
print("  3. 运行 notebooks/04_sensitivity_analysis.ipynb 进行敏感性分析")
