import os
import scanpy as sc
import omicverse as ov
import matplotlib.pyplot as plt

adata = sc.read_h5ad("/work/home/msdwgclab/xinmin/work/kidney_transplant/04_anno/adata_anno.h5ad")

adata = adata[adata.obs["cell_type"] == "T cells"].copy()

adata = ov.pp.preprocess(adata, mode="shiftlog|pearson", n_HVGs=2000, target_sum=1e4)

sc.pp.regress_out(adata, ["nUMIs", "mito_perc"])

sc.pp.scale(adata, max_value=10)

sc.tl.pca(adata, n_comps=30)

adata.obsm["scaled|original|X_pca"] = adata.obsm["X_pca"].copy()

ov.single.batch_correction(adata, batch_key="sample", methods="harmony", n_pcs=25)

sc.pp.neighbors(adata, n_neighbors=20, n_pcs=25, use_rep="X_pca_harmony")

sc.tl.umap(adata)

sc.tl.leiden(adata, resolution=0.6, key_added="leiden")

print(adata.obs["leiden"].value_counts().sort_index())

sc.pl.umap(adata, color="leiden", legend_loc="on data")

outdir = "/work/home/msdwgclab/xinmin/work/kidney_transplant/05_Tcell"

os.makedirs(outdir, exist_ok=True)

adata.write_h5ad(outdir + "/adata_T.h5ad")

plt.savefig(outdir + "/Tcell_umap.pdf", dpi=300, bbox_inches="tight")
