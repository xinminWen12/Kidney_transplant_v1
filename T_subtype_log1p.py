import scanpy as sc
import omicverse as ov
import matplotlib.pyplot as plt
import os

adata = sc.read_h5ad("/work/home/msdwgclab/xinmin/work/kidney_transplant/04_anno/adata_anno.h5ad")

adata = adata[adata.obs["cell_type"] == "T cells"].copy()

# 保留必要的obs信息
keep_obs = ['sample', 'group', 'years', 'cell_type', 'nUMIs', 'detected_genes', 'mito_perc']
adata.obs = adata.obs[keep_obs].copy()

# 第一步：预处理得到 log1p 数据
adata = ov.pp.preprocess(adata, mode="shiftlog|pearson", n_HVGs=2000, target_sum=1e4)

# ========== 用 layers 保存 log1p 数据 ==========
adata.layers["log1p"] = adata.X.copy()  # 保存到 layers
print(f"log1p 数据范围: [{adata.layers['log1p'].min():.2f}, {adata.layers['log1p'].max():.2f}]")
# ============================================

# 第二步：回归和scale（用于降维聚类）
sc.pp.regress_out(adata, ["nUMIs", "mito_perc"])
sc.pp.scale(adata, max_value=10)

# 降维聚类（用scale后的数据 adata.X）
sc.tl.pca(adata, n_comps=30)
adata.obsm["scaled|original|X_pca"] = adata.obsm["X_pca"].copy()

ov.single.batch_correction(adata, batch_key="sample", methods="harmony", n_pcs=25)

sc.pp.neighbors(adata, n_neighbors=20, n_pcs=25, use_rep="X_pca_harmony")
sc.tl.umap(adata)

# 多个分辨率
for r in [0.6, 0.8, 1.0]:
    sc.tl.leiden(adata, resolution=r, key_added=f"leiden_{r}")
    print(f"\nresolution={r}")
    print(adata.obs[f"leiden_{r}"].value_counts().sort_index())

# 作图
outdir = "/work/home/msdwgclab/xinmin/work/kidney_transplant/05_Tcell_log1p"
os.makedirs(outdir, exist_ok=True)

for r in [0.6, 0.8, 1.0]:
    sc.pl.umap(adata, color=f"leiden_{r}", legend_loc="on data", show=False)
    plt.savefig(f"{outdir}/Tcell_umap_leiden_{r}.pdf", dpi=300, bbox_inches="tight")
    plt.close()

# ========== 计算 cytotoxic_score（从 layers 读取）==========
sc.tl.score_genes(
    adata,
    ["GZMB", "PRF1", "NKG7", "GNLY", "FGFBP2", "GZMH"],
    score_name="cytotoxic_score",
    layer="log1p"  # 关键！从 layers 读取未 scale 的数据
)

# 验证 score 的分布
print(f"\ncytotoxic_score 范围: [{adata.obs['cytotoxic_score'].min():.3f}, {adata.obs['cytotoxic_score'].max():.3f}]")
print(f"负分细胞比例: {(adata.obs['cytotoxic_score'] < 0).mean():.2%}")

# 保存数据（layers 会自动保存）
adata.write_h5ad(f"{outdir}/adata_T.h5ad")
