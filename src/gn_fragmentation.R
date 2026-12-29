# Title: Fragmentation with analogyR
# Description: Counts, for each pair of forms, the fragmentation of the proportion that
#   Guzman Naranjo's analogyR package builds between them: the number of positions where
#   the two sides have different material (his "number of non-variables"). Reports the
#   count for the first proportion analogyR returns and the smallest count over all the
#   proportions it returns.
# Inputs: ITEMS.csv (columns pair, form_x, form_y, x, y, from src/export_pairs.py), OUT.csv
# Outputs: OUT.csv (the input columns plus n_alt, frag_first, frag_min, prop_first)
# Dependencies: R, analogyR (https://gitlab.com/mguzmann89/analogyR, GPL-3) and its
#   dependencies Rcpp, RcppParallel, RcppArmadillo, stringr, dplyr; run with a UTF-8 locale
# Author: Ahmad Yasin
# License: MIT

suppressMessages(library(analogyR))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE, encoding = "UTF-8")
frag_of <- function(p) {
  sides <- strsplit(p, " \u21cb ", fixed = TRUE)[[1]]
  slots <- lapply(sides, function(s) {
    toks <- strsplit(s, " ", fixed = TRUE)[[1]]
    isv <- grepl("^<X", toks)
    # material between variables: group consecutive non-variable tokens by the variable that precedes them
    grp <- cumsum(isv)
    vars <- toks[isv]
    keys <- c("^", vars)
    sapply(0:length(vars), function(g) {
      k <- keys[g + 1]
      paste(toks[!isv & grp == g], collapse = "")
    }) -> mat
    names(mat) <- keys
    mat
  })
  a <- slots[[1]]; b <- slots[[2]]
  ks <- union(names(a), names(b))
  sum(sapply(ks, function(k) !identical(unname(ifelse(is.na(a[k]), "", a[k])), unname(ifelse(is.na(b[k]), "", b[k])))))
}
an <- analogy_build(d$x, d$y)
d$n_alt <- sapply(an, length)
d$frag_first <- sapply(an, function(v) if (length(v)) frag_of(v[[1]]) else NA)
d$frag_min <- sapply(an, function(v) if (length(v)) min(sapply(v, frag_of)) else NA)
d$prop_first <- sapply(an, function(v) if (length(v)) v[[1]] else NA)
write.csv(d, args[2], row.names = FALSE, fileEncoding = "UTF-8")
