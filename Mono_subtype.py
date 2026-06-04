import os
import scanpy as sc
import omicverse as ov
import matplotlib.pyplot as plt

adata = sc.read_h5ad("/work/home/msdwgclab/xinmin/work/kidney_transplant/04_anno/adata_anno.h5ad")

# ?? Monocytes
adata = adata[adata.obs["cell_type"] == "Monocytes"].copy()

# ?????obs??
keep_obs = ['sample', 'group', 'years', 'cell_type', 'nUMIs', 'detected_genes', 'mito_perc']
adata.obs = adata.obs[keep_obs].copy()

adata = ov.pp.preprocess(adata, mode="shiftlog|pearson", n_HVGs=2000, target_sum=1e4)

sc.pp.regress_out(adata, ["nUMIs", "mito_perc"])

sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata, n_comps=30)

adata.obsm["scaled|original|X_pca"] = adata.obsm["X_pca"].copy()

ov.single.batch_correction(adata, batch_key="sample", methods="harmony", n_pcs=25)

sc.pp.neighbors(adata, n_neighbors=20, n_pcs=25, use_rep="X_pca_harmony")

sc.tl.umap(adata)

# ?????
for r in [0.6, 0.8, 1.0]:
    sc.tl.leiden(adata, resolution=r, key_added=f"leiden_{r}")
    print(f"\nresolution={r}")
    print(adata.obs[f"leiden_{r}"].value_counts().sort_index())

# ?????? Monocytes
outdir = "/work/home/msdwgclab/xinmin/work/kidney_transplant/05_Monocytes"
os.makedirs(outdir, exist_ok=True)

for r in [0.6, 0.8, 1.0]:
    sc.pl.umap(adata, color=f"leiden_{r}", legend_loc="on data", show=False)
    plt.savefig(f"{outdir}/Monocytes_umap_leiden_{r}.pdf", dpi=300, bbox_inches="tight")
    plt.close()

# ????
adata.write_h5ad(f"{outdir}/adata_Monocytes.h5ad")
