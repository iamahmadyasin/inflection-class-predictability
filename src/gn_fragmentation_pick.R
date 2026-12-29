# Title: Fragmentation with Guzman Naranjo's own choice of proportion
# Description: For every pair of forms, picks the proportion that Guzman Naranjo's
#   pipeline uses (analogyR's analogy_2cells with metathesis 5, as called by
#   process_pair in his scripts: among the proportions that fit a pair, the one that fits
#   the most pairs of the same two cells) and counts its fragmentation in two ways: his
#   count (count_markers in his functions.R: the number of separate stretches of fixed
#   material on the two sides together) and the number of positions where the two sides
#   differ.
# Inputs: ITEMS.csv (columns pair, form_x, x, y; as written by src/gn_fragmentation.R),
#   OUT.csv
# Outputs: OUT.csv (pair, form_x, prop_pick, frag_gn, frag_pos)
# Dependencies: R, analogyR (https://gitlab.com/mguzmann89/analogyR, GPL-3); run with a
#   UTF-8 locale
# Author: Ahmad Yasin
# License: MIT

suppressMessages(library(analogyR))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1], stringsAsFactors = FALSE, encoding = "UTF-8")

# Guzman Naranjo's count_markers (functions.R), for one proportion
count_markers <- function(y) {
  y <- gsub(" ", "", y, fixed = TRUE)
  y <- gsub("<.*?>", "\u21cb", y, perl = TRUE)
  z <- strsplit(y, "\u21cb", fixed = TRUE)[[1]]
  length(z[z != ""])
}

# positions where the two sides differ (as in src/gn_fragmentation.R)
frag_pos <- function(p) {
  sides <- strsplit(p, " \u21cb ", fixed = TRUE)[[1]]
  if (length(sides) == 1) sides <- c(sides, "")
  slots <- lapply(sides, function(s) {
    toks <- strsplit(s, " ", fixed = TRUE)[[1]]
    toks <- toks[toks != ""]
    isv <- grepl("^<X", toks)
    grp <- cumsum(isv)
    vars <- toks[isv]
    keys <- c("^", vars)
    mat <- sapply(0:length(vars), function(g) paste(toks[!isv & grp == g], collapse = ""))
    names(mat) <- keys
    mat
  })
  a <- slots[[1]]; b <- slots[[2]]
  ks <- union(names(a), names(b))
  get <- function(v, k) if (k %in% names(v)) v[[k]] else ""
  sum(sapply(ks, function(k) get(a, k) != get(b, k)))
}

out <- do.call(rbind, lapply(split(d, d$pair), function(s) {
  pick <- suppressMessages(suppressWarnings(analogy_2cells(s$x, s$y, .metathesis = 5)))
  data.frame(pair = s$pair, form_x = s$form_x, prop_pick = pick,
             frag_gn = sapply(pick, count_markers), frag_pos = sapply(pick, frag_pos),
             stringsAsFactors = FALSE)
}))
write.csv(out, args[2], row.names = FALSE, fileEncoding = "UTF-8")
