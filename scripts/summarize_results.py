"""Validate five-seed results and update the complete benchmark summaries."""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
SEEDS = {'1', '2', '3', '4', '5'}
DOMAINS = ('li_ion', 'calb', 'na_ion', 'zn_ion')
TASKS = ('soh_traj', 'soh_point', 'rul')
LEVELS = ('L1', 'L2', 'L3', 'L4')
MODELS = (
    ('autoformer', 'Autoformer'), ('batlinet', 'BatLiNet'), ('bigru', 'BiGRU'), ('bilstm', 'BiLSTM'),
    ('cnn', 'CNN'), ('cnn_astlstm', 'CNN-ASTLSTM'), ('dlinear', 'DLinear'), ('gru', 'GRU'),
    ('hcnn', 'HCNN'), ('ic2ml', 'IC2ML'), ('itransformer', 'iTransformer'), ('lstm', 'LSTM'),
    ('micn', 'MICN'), ('mlp', 'MLP'), ('patchtst', 'PatchTST'), ('severson', 'Severson'),
    ('timemixer', 'TimeMixer'), ('transformer', 'Transformer'),
)
DISPLAY = dict(MODELS)
DOMAIN_NAMES = {
    'li_ion': ('Li-ion', '锂离子'),
    'calb': ('CALB', 'CALB'),
    'na_ion': ('Na-ion', 'Na-ion'),
    'zn_ion': ('Zn-ion', 'Zn-ion'),
}
TASK_NAMES = {
    'soh_traj': ('SOH Trajectory', 'SOH 轨迹'),
    'soh_point': ('SOH Point', 'SOH 点估计'),
    'rul': ('RUL', 'RUL'),
}
METRICS = ('rmse', 'mae', 'mape')


def load_summary(domain: str, task: str, model: str) -> dict:
    path = RESULTS / domain / task / model / 'summary.json'
    data = json.loads(path.read_text())
    if data.get('domain') != domain or data.get('task') != task or data.get('model') != model:
        raise ValueError(f'identity mismatch: {path}')
    if data.get('n_seeds') != 5 or set(data.get('seeds', {})) != SEEDS:
        raise ValueError(f'incomplete five-seed summary: {path}')
    return data


def collect_external() -> dict | None:
    root = RESULTS / 'external/cmu_evtol'
    if not root.exists():
        return None
    records = {}
    for task in TASKS:
        records[task] = {}
        for model, _ in MODELS:
            path = root / task / model / 'summary.json'
            if not path.exists():
                return None
            result = json.loads(path.read_text())
            if (result.get('n_seeds') != 5 or set(result.get('seeds', {})) != SEEDS
                    or result.get('source_domain') != 'four_level'):
                raise ValueError(f'incomplete or wrong-checkpoint external summary: {path}')
            records[task][model] = result['statistics']
    return records


def collect() -> dict:
    models = MODELS
    standard = {}
    for domain in DOMAINS:
        standard[domain] = {}
        for task in TASKS:
            standard[domain][task] = {
                model: load_summary(domain, task, model)['statistics']
                for model, _ in models
            }
    four_level = {}
    for task in TASKS:
        four_level[task] = {
            model: load_summary('four_level', task, model)['statistics']
            for model, _ in models
        }
    summary = {
        'seeds': [1, 2, 3, 4, 5],
        'n_experiments': len(models) * 5 * (len(DOMAINS) + 1) * len(TASKS),
        'metric_order': list(METRICS),
        'standard_domains': standard,
        'four_level': four_level,
    }
    external = collect_external()
    if external is not None:
        summary['external_cmu_evtol'] = external
    return summary


def value(stats: dict, metric: str) -> tuple[float, float]:
    return stats['mean'][metric], stats['std'][metric]


def formatted(stats: dict, metric: str, best: float, nowrap: bool = False, html: bool = False) -> str:
    mean, std = value(stats, metric)
    if metric == 'mape':
        text = f'{100 * mean:.2f} ± {100 * std:.2f}%'
    else:
        text = f'{mean:.4f} ± {std:.4f}'
    if nowrap:
        text = text.replace(' ± ', '&nbsp;±&nbsp;')
    if not math.isclose(mean, best, rel_tol=1e-12, abs_tol=1e-15):
        return text
    return f'<strong>{text}</strong>' if html else f'**{text}**'


def ranked_models(records: dict, models: tuple, columns: tuple) -> list:
    wins = {model: 0 for model, _ in models}
    ranks = {model: 0 for model, _ in models}
    for level, metric in columns:
        values = {
            model: value(records[model][level] if level else records[model], metric)[0]
            for model, _ in models
        }
        best = min(values.values())
        for position, model in enumerate(sorted(values, key=lambda name: (values[name], name))):
            ranks[model] += position
            wins[model] += math.isclose(values[model], best, rel_tol=1e-12, abs_tol=1e-15)
    return sorted(models, key=lambda item: (wins[item[0]], -ranks[item[0]], item[0]))


def standard_table(records: dict, models: tuple) -> str:
    best = {metric: min(value(records[model], metric)[0] for model, _ in models)
            for metric in METRICS}
    rows = ['| Model | RMSE | MAE | MAPE |', '|:---:|:---:|:---:|:---:|']
    for model, name in ranked_models(records, models, tuple((None, metric) for metric in METRICS)):
        cells = [formatted(records[model], metric, best[metric]) for metric in METRICS]
        rows.append(f"| {name} | " + ' | '.join(cells) + ' |')
    return '\n'.join(rows)


def four_level_table(records: dict, models: tuple) -> str:
    best = {
        level: {
            metric: min(value(records[model][level], metric)[0] for model, _ in models
                        if level in records[model])
            for metric in METRICS
        }
        for level in LEVELS
        if any(level in records[model] for model, _ in models)
    }
    lines = [
        '<table align="center">', '<thead>', '<tr>',
        '<th align="center" nowrap rowspan="2">Model</th>',
        *[f'<th align="center" nowrap colspan="3">{level}</th>' for level in LEVELS],
        '</tr>', '<tr>',
        *['<th align="center" nowrap>RMSE</th><th align="center" nowrap>MAE</th><th align="center" nowrap>MAPE</th>'
          for _ in LEVELS],
        '</tr>', '</thead>', '<tbody>',
    ]
    columns = tuple((level, metric) for level in best for metric in METRICS)
    for model, name in ranked_models(records, models, columns):
        lines += ['<tr>', f'<td align="center" nowrap>{name}</td>']
        for level in LEVELS:
            if level not in records[model]:
                lines += ['<td align="center" nowrap>-</td>'] * 3
            else:
                lines += [
                    f'<td align="center" nowrap>{formatted(records[model][level], metric, best[level][metric], nowrap=True, html=True)}</td>'
                    for metric in METRICS
                ]
        lines += ['</tr>']
    lines += ['</tbody>', '</table>']
    return '\n'.join(lines)


def results_section(summary: dict, chinese: bool) -> str:
    models = tuple(
        (model, DISPLAY[model])
        for model in summary['standard_domains'][DOMAINS[0]][TASKS[0]]
    )
    if chinese:
        lines = [
            '## 结果', '',
            f'四个数据集与 Four-Level 划分共覆盖 3 个任务、{len(models)} 个模型、5 个训练种子，即 {summary["n_experiments"]:,} 个完整实验。结果为五个种子的**均值 ± 总体标准差**；粗体标出各指标均值最优的模型。每张表按最优指标数量从少到多排列，数量相同时按所有指标的平均名次排列，表现较好的模型在下方。RMSE、MAE 和 MAPE 均越低越好，MAPE 以百分数表示。', '',
            '### 四个数据集', '',
        ]
    else:
        lines = [
            '## Results', '',
            f'Across four datasets and the Four-Level split, we report three tasks, {len(models)} models, and five training seeds: {summary["n_experiments"]:,} complete experiments. Values are **mean ± population standard deviation** over five seeds. Bold marks the lowest mean in each metric column. Each table runs from fewer best-in-column results at the top to more at the bottom; ties are ranked by average position across all metric columns. RMSE, MAE, and MAPE are lower-is-better; MAPE is shown as a percentage.', '',
            '### Four Datasets', '',
        ]
    for domain in DOMAINS:
        lines += [f"#### {DOMAIN_NAMES[domain][1 if chinese else 0]}", '']
        for task in TASKS:
            lines += [f"##### {TASK_NAMES[task][1 if chinese else 0]}", '',
                      standard_table(summary['standard_domains'][domain][task], models), '']
    if chinese:
        lines += [
            '### Four-Level', '',
            'Four-Level 表使用两行表头：第一行是泛化层级，第二行依次为 RMSE、MAE、MAPE。表格中的数值使用不换行格式。', '',
            '**为什么 RUL 没有 L1：** L1 测试集由 HUST batch 8–9 的 16 块电池组成。这些电池在现有记录中均未下降到 80% SOH 阈值，因此没有可作为真值的 EOL，也无法构造 RUL 测试样本。对应位置以 `-` 表示。', '',
        ]
    else:
        lines += [
            '### Four-Level', '',
            'Four-Level tables use a two-row header: the first row gives the generalization level and the second gives RMSE, MAE, and MAPE. Values within each table use nonbreaking spacing.', '',
            '**Why RUL has no L1 result:** the L1 test set contains 16 cells from HUST batches 8–9. None reaches the 80% SOH threshold within its recorded lifetime, so no ground-truth EOL or valid RUL test sample can be constructed. These entries are shown as `-`.', '',
        ]
    for task in TASKS:
        lines += [f"#### {TASK_NAMES[task][1 if chinese else 0]}", '',
                  four_level_table(summary['four_level'][task], models), '']
    if 'external_cmu_evtol' in summary:
        if chinese:
            lines += [
                '### CMU eVTOL 场景测评', '',
                '使用已有 Four-Level 模型权重，直接测评 [CMU eVTOL](https://doi.org/10.1184/R1/14226830) 的 22 块电芯，不参与训练。容量测试的放电电流按时间做安时积分，再以 3.0 Ah 额定容量计算 SOH。SOH Point 仅评估 443 个实测容量测试点；SOH Trajectory 的圈间标签由相邻容量测试线性插值得到；RUL 仅评估 6 块实测跨过 80% SOH 的电芯，EOL 取首次低于阈值的容量测试圈。SOH Trajectory 和 RUL 使用前 100 圈构造历史观测窗口。', '',
            ]
        else:
            lines += [
                '### CMU eVTOL Scenario Evaluation', '',
                'Existing Four-Level checkpoints are evaluated without retraining on 22 cells from [CMU eVTOL](https://doi.org/10.1184/R1/14226830). Discharge current from complete capacity tests is integrated over time and divided by the 3.0 Ah nominal capacity for SOH. SOH Point uses 443 measured capacity-test points; SOH Trajectory labels are linearly interpolated between adjacent tests; RUL uses only the six cells observed crossing 80% SOH, with EOL at the first below-threshold capacity test. SOH Trajectory and RUL use the first 100 cycles as history windows.', '',
            ]
        for task in TASKS:
            lines += [f"#### {TASK_NAMES[task][1 if chinese else 0]}", '',
                      standard_table(summary['external_cmu_evtol'][task], models), '']
        if chinese:
            lines += ['[RoboBATT](https://doi.org/10.5281/zenodo.21853137) 的放电电流可以按时间积分，得到观测区间的安时吞吐量；数据不含完整充电 V/I 曲线及纵向老化/EOL 真值，积分吞吐量也不能直接作为独立验证的完整放电容量，因此当前任务不生成误差表。适用性审计见 `results/external/robobatt/eligibility.json`。', '']
        else:
            lines += ['[RoboBATT](https://doi.org/10.5281/zenodo.21853137) supports amp-hour integration of observed discharge current to obtain interval throughput. It has no complete charging V/I curves or longitudinal aging/EOL targets, and interval throughput is not an independently verified full-discharge capacity; therefore, the current tasks have no error tables for this dataset. See `results/external/robobatt/eligibility.json` for the audit.', '']
    return '\n'.join(lines).rstrip() + '\n\n'


def update_readme(path: Path, section: str, chinese: bool) -> None:
    text = path.read_text()
    start_heading = '## 结果\n' if chinese else '## Results\n'
    end_heading = '## 安装\n' if chinese else '## Installation\n'
    start = text.index(start_heading)
    end = text.index(end_heading, start)
    path.write_text(text[:start] + section + text[end:])


def main() -> None:
    summary = collect()
    (RESULTS / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    update_readme(ROOT / 'README.md', results_section(summary, False), False)
    update_readme(ROOT / 'README-ZH.md', results_section(summary, True), True)
    print(f"summarized {summary['n_experiments']} complete experiments")


if __name__ == '__main__':
    main()
