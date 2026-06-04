import scanpy as sc
import omicverse as ov
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import contextlib
import io
from pathlib import Path

# ==================== 1. 设置 ====================
ov.plot_set(font_path='Arial')
ov.settings.cpu_gpu_mixed_init()

# 设置路径和输出目录
input_file = "/work/home/msdwgclab/xinmin/work/kidney_transplant/03_merge/all_samples_processed.h5ad"
output_dir = Path("/work/home/msdwgclab/xinmin/work/kidney_transplant/04_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

# ==================== 2. 读取数据 ====================
print("="*50)
print("1. 读取合并后的数据")
print("="*50)
adata = sc.read_h5ad(input_file)
print(f"数据形状: {adata.n_obs} cells, {adata.n_vars} genes")

# ==================== 3. 预处理 ====================
print("\n" + "="*50)
print("2. 预处理：筛选高变基因")
print("="*50)

# 注意：这里只做高变基因筛选，不做标准化
adata = ov.pp.preprocess(
    adata,
    mode='shiftlog|pearson',
    n_HVGs=3000,
    target_sum=50*1e4,
    identify_robust=True,
)
print(f"高变基因数量: {sum(adata.var.highly_variable_features)}")

# ==================== 4. 只保留高变基因 ====================
print("\n" + "="*50)
print("3. 只保留高变基因")
print("="*50)
adata.raw = adata
adata = adata[:, adata.var.highly_variable_features]
print(f"筛选后数据形状: {adata.n_obs} cells, {adata.n_vars} genes")

# ==================== 5. 使用 Scanpy 进行标准化和PCA ====================
print("\n" + "="*50)
print("4. 标准化和PCA降维（使用Scanpy）")
print("="*50)

# 方法1：直接对 .X 矩阵进行操作（避免使用 adata.layers['scaled']）
# 先对数标准化（如果还没做的话）
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# 然后标准化和PCA
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=50, svd_solver='arpack')

print(f"PCA完成，前5个主成分解释方差比: {adata.uns['pca']['variance_ratio'][:5]}")

# 保存PCA图
fig, ax = plt.subplots(figsize=(10, 8))
sc.pl.pca(adata, color='sample', ax=ax, show=False, size=5)
plt.title("PCA - All Samples")
plt.savefig(output_dir / "pca_by_sample.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"PCA图已保存: {output_dir / 'pca_by_sample.png'}")

# 为了兼容可能的omicverse函数，创建期望的键名
adata.obsm['scaled|original|X_pca'] = adata.obsm['X_pca']

# ==================== 6. 构建邻居图和UMAP ====================
print("\n" + "="*50)
print("5. 构建邻居图和UMAP")
print("="*50)

# 使用Scanpy构建邻居图
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50)

# 计算UMAP
sc.tl.umap(adata)
print("UMAP计算完成")

# 保存UMAP图（按样本）
fig, ax = plt.subplots(figsize=(12, 10))
sc.pl.umap(adata, color='sample', ax=ax, show=False, size=5)
plt.title("UMAP - All Samples")
plt.savefig(output_dir / "umap_by_sample.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"UMAP图已保存: {output_dir / 'umap_by_sample.png'}")

# ==================== 7. 聚类（使用Leiden，手动选择分辨率） ====================
print("\n" + "="*50)
print("6. 聚类分析")
print("="*50)

# 由于数据量大，auto_resolution可能很慢，我们手动尝试几个分辨率
resolutions = [0.2, 0.4, 0.6, 0.8, 1.0]
for res in resolutions:
    sc.tl.leiden(adata, resolution=res, key_added=f'leiden_{res}')
    
# 也可以使用auto_resolution（如果太慢可以跳过）
print("尝试自动选择分辨率...")
try:
    with contextlib.redirect_stdout(io.StringIO()):
        adata, best, scores = ov.single.auto_resolution(
            adata,
            resolutions=resolutions,
            n_subsamples=5,
            n_null_subsamples=3,
            random_state=0,
            key_added='leiden_auto',
            use_rep='neighbors',
        )
    print(f"✓ 自动选择的最佳分辨率: r = {best}")
    adata.obs['leiden'] = adata.obs['leiden_auto']
    
    # 绘制分辨率曲线
    fig, ax = plt.subplots(figsize=(8, 6))
    ov.pl.auto_resolution_curve(adata)
    plt.tight_layout()
    plt.savefig(output_dir / "auto_resolution_curve.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"分辨率曲线图已保存: {output_dir / 'auto_resolution_curve.png'}")
except:
    # 如果auto_resolution失败，使用默认分辨率0.5
    print("自动分辨率选择失败，使用分辨率0.5")
    sc.tl.leiden(adata, resolution=0.5, key_added='leiden')
    best = 0.5

# ==================== 8. 保存聚类可视化 ====================
print("\n" + "="*50)
print("7. 保存聚类可视化")
print("="*50)

# UMAP按聚类着色
fig, ax = plt.subplots(figsize=(12, 10))
sc.pl.umap(adata, color='leiden', ax=ax, show=False, legend_loc='on data', size=5)
plt.title(f"UMAP - Clusters (resolution={best})")
plt.savefig(output_dir / "umap_by_cluster.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"聚类UMAP图已保存: {output_dir / 'umap_by_cluster.png'}")

# 组合图（样本+聚类）
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
sc.pl.umap(adata, color='sample', ax=axes[0], show=False, size=3, title='By Sample')
sc.pl.umap(adata, color='leiden', ax=axes[1], show=False, size=3, title=f'By Cluster (r={best})', legend_loc='on data')
plt.suptitle("UMAP Visualization", fontsize=16)
plt.tight_layout()
plt.savefig(output_dir / "umap_combined.png", dpi=300, bbox_inches='tight')
plt.close()
print(f"组合UMAP图已保存: {output_dir / 'umap_combined.png'}")

# ==================== 9. 保存处理后的数据 ====================
print("\n" + "="*50)
print("8. 保存处理后的数据")
print("="*50)
output_h5ad = output_dir / "adata_processed.h5ad"
adata.write(output_h5ad, compression='lzf')
print(f"数据已保存: {output_h5ad}")
print(f"文件大小: {output_h5ad.stat().st_size / 1024 / 1024:.2f} MB")

# ==================== 10. 输出统计摘要 ====================
print("\n" + "="*50)
print("9. 分析摘要")
print("="*50)

# 显示各样本中每个细胞群的分布
print("\n各样本中细胞群分布:")
cross_tab = pd.crosstab(adata.obs['sample'], adata.obs['leiden'])
print(cross_tab)

# 保存细胞群分布表
cross_tab.to_csv(output_dir / "cluster_sample_distribution.csv")
print(f"\n细胞群分布表已保存: {output_dir / 'cluster_sample_distribution.csv'}")

print(f"""
┌─────────────────────────────────────────────────┐
│               分析完成统计摘要                    │
├─────────────────────────────────────────────────┤
│ 细胞总数:             {adata.n_obs:,} cells
│ 高变基因数:           {adata.n_vars:,} genes
│ PCA维度:             50
│ 邻居数:              15
│ 聚类分辨率:          {best}
│ 聚类群数量:          {len(adata.obs['leiden'].unique())}
│ 输出文件:            {output_h5ad.name}
└─────────────────────────────────────────────────┘
""")