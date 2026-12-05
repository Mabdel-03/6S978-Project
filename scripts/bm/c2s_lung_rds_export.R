# Export the GSE280502 (Kim 2024 lung organoid ALI) Seurat object to MatrixMarket + CSV for the c2s family.
# Only SeuratObject + Matrix are installed (no Seurat), so slots are read directly.
args <- commandArgs(trailingOnly = TRUE)
inp <- args[1]; outd <- args[2]
dir.create(outd, showWarnings = FALSE, recursive = TRUE)
suppressMessages({library(Matrix); library(SeuratObject)})
so <- readRDS(inp)
cat("class:", class(so), " version:", tryCatch(as.character(so@version), error=function(e) "?"), "\n")
md <- so@meta.data
cat("meta columns:", paste(colnames(md), collapse=", "), "\n")
for (cn in colnames(md)) { v <- md[[cn]]; if (is.character(v) || is.factor(v)) { u <- unique(as.character(v)); if (length(u) < 60) { cat("==", cn, ":\n"); print(table(as.character(v))) } } }
a <- so@assays[["RNA"]]
cat("assay class:", class(a), "\n")
cnt <- NULL
if (inherits(a, "Assay5")) {
  cat("layers:", paste(names(a@layers), collapse=", "), "\n")
  ln <- grep("^counts", names(a@layers), value = TRUE)
  mats <- lapply(ln, function(l) { m <- a@layers[[l]]; m })
  cells <- rownames(a@cells); feats <- rownames(a@features)
  if (length(ln) == 1) { cnt <- a@layers[[ln]]; dimnames(cnt) <- list(feats[a@features[[ln]]], cells[a@cells[[ln]]]) } else {
    cnt <- do.call(cbind, lapply(ln, function(l) { m <- a@layers[[l]]; dimnames(m) <- list(feats[a@features[[l]]], cells[a@cells[[l]]]); m }))
  }
} else {
  cnt <- a@counts
}
cnt <- as(cnt, "CsparseMatrix")
cat("counts dim:", dim(cnt), " max:", max(cnt@x), " frac integer:", mean(cnt@x == round(cnt@x)), "\n")
writeMM(cnt, file.path(outd, "counts.mtx"))
write.csv(data.frame(gene = rownames(cnt)), file.path(outd, "genes.csv"), row.names = FALSE)
write.csv(cbind(barcode = colnames(cnt), md[colnames(cnt), , drop = FALSE]), file.path(outd, "obs.csv"), row.names = FALSE)
cat("DONE\n")
