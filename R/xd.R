#' xD — Expected Dribbling (Jaime Barrio) · versiones v1.1 (corregida) y v2 (calibrada) en R
#'
#' Port del paquete Python `xd/`, con los mismos resultados. La versión v1 del
#' TFM sigue en xDCalculator.R, sin tocar.
#'
#' Uso:
#'   source("R/xd.R")
#'   modelo <- xd_load_model("model")
#'   f  <- xd_frame_features(freeze_frame, event_x = 102, event_y = 24)
#'   xd_v2(modelo, x = 102, y = 24, velocity = 22, angle = 15, features = f, minute = 77)
#'
#' Coordenadas: yardas StatsBomb (120×80), en dirección de ataque.
#' Distancias del freeze frame: metros.

YARD_TO_M <- 0.9144

#' Carga la matriz Z_campo (18×9) y los parámetros de v2
xd_load_model <- function(model_dir = "model") {
  grid <- utils::read.csv(file.path(model_dir, "zcampo_18x9.csv"))
  zm <- matrix(NA_real_, nrow = 18, ncol = 9)
  zm[cbind(grid$ix + 1, grid$iy + 1)] <- grid$pct_exito
  list(zmatrix = zm,
       v2 = jsonlite::fromJSON(file.path(model_dir, "xd_v2.json")))
}

#' Z_campo empírico para una posición (vectorizado)
xd_zcampo <- function(model, x, y) {
  ix <- pmin(pmax(floor(x / 120 * 18), 0), 17)
  iy <- pmin(pmax(floor(y / 80 * 9), 0), 8)
  model$zmatrix[cbind(ix + 1, iy + 1)]
}

#' Variables de distancia del freeze frame 360.
#'
#' Acepta el freeze_frame de StatsBomb con `location` (lista c(x, y)) o con
#' `location.x` / `location.y`. Si se pasa la posición del evento, corrige los
#' frames que StatsBomb publica girados 180° (pasa en los regates fallidos).
xd_frame_features <- function(freeze_frame, event_x = NULL, event_y = NULL) {
  ff <- freeze_frame
  if (!"location.x" %in% names(ff)) {
    ff$location.x <- vapply(ff$location, function(l) l[1], numeric(1))
    ff$location.y <- vapply(ff$location, function(l) l[2], numeric(1))
  }
  actor <- ff[ff$actor, ]
  if (nrow(actor) == 0) stop("No hay actor en el freeze frame")
  ax <- actor$location.x[1]
  ay <- actor$location.y[1]
  status <- "ok"

  if (!is.null(event_x)) {
    d  <- sqrt((ax - event_x)^2 + (ay - event_y)^2)
    dm <- sqrt((ax - (120 - event_x))^2 + (ay - (80 - event_y))^2)
    if (d > 3 && dm <= 5) {
      ff$location.x <- 120 - ff$location.x
      ff$location.y <- 80 - ff$location.y
      ax <- 120 - ax
      ay <- 80 - ay
      status <- "mirrored"
    } else if (d > 3) {
      status <- "misaligned"
    }
  }

  o <- ff[!ff$actor, ]
  dist <- sqrt((o$location.x - ax)^2 + (o$location.y - ay)^2) * YARD_TO_M
  tm <- dist[o$teammate]
  op <- dist[!o$teammate]
  list(
    x = ax, y = ay, frame_status = status,
    tm_close = sum(tm < 3), tm_medium = sum(tm >= 3 & tm < 5), tm_far = sum(tm >= 5 & tm < 10),
    def_vclose = sum(op < 2), def_close = sum(op >= 2 & op < 5),
    def_dist = if (length(op) > 0) min(op) else 10
  )
}

.f <- function(features, name, default) {
  v <- features[[name]]
  if (is.null(v)) default else ifelse(is.na(v), default, v)
}

#' xD v1.1 — fórmula A · (1 − D) · X corregida (índice de dificultad, sin calibrar)
xd_v11 <- function(model, x, y, velocity = 15, angle = 15, features = list(),
                   minute = 45, attacker_minutes_played = 45,
                   defender_minutes_played = 45, goal_difference = 0) {
  velocity <- ifelse(is.na(velocity), 15, velocity)
  angle <- ifelse(is.na(angle), 15, angle)
  attacker_minutes_played <- ifelse(is.na(attacker_minutes_played), 45, attacker_minutes_played)
  defender_minutes_played <- ifelse(is.na(defender_minutes_played), 45, defender_minutes_played)
  goal_difference <- ifelse(is.na(goal_difference), 0, goal_difference)
  z  <- xd_zcampo(model, x, y)
  V  <- 0.5 + 0.3 * pmin(velocity / 36, 1)
  C  <- (1 + 0.06 * .f(features, "tm_close", 0)) * (1 + 0.03 * .f(features, "tm_medium", 0)) *
        (1 + 0.015 * .f(features, "tm_far", 0))
  Md <- 0.725 - 0.125 * cos(angle * pi / 180)
  A  <- z * V * C * Md

  d  <- pmin(.f(features, "def_dist", 10), 10)
  Dp <- 0.3 + 0.4 * (1 - d / 10)^2
  Dc <- pmin(1, 0.7 + 0.15 * .f(features, "def_vclose", 0) + 0.10 * .f(features, "def_close", 0))
  D  <- Dp * Dc

  ft <- function(m) 0.95 + 0.05 * (1 - (pmin(m, 90) / 90)^2)
  Ft <- ft(attacker_minutes_played) / ft(defender_minutes_played)
  gd <- goal_difference
  Mp <- ifelse(gd >= 3, 0.97, ifelse(gd >= 1, 0.98, ifelse(gd == 0, 1.00, ifelse(gd == -1, 0.99, 0.98))))
  Tm <- ifelse(minute >= 80, 0.98, 1.0)
  X  <- Ft * Mp * Tm

  pmax(0, pmin(1, A * (1 - D) * X))
}

#' xD v2 — probabilidad calibrada de completar el regate (versión de referencia)
xd_v2 <- function(model, x, y, velocity = NA, angle = NA, features = list(),
                  minute = 45, attacker_minutes_played = 45,
                  defender_minutes_played = 45, goal_difference = 0) {
  p <- model$v2
  z <- pmin(pmax(xd_zcampo(model, x, y), 1e-3), 1 - 1e-3)
  att <- ifelse(is.na(attacker_minutes_played), 45, attacker_minutes_played)
  dfn <- ifelse(is.na(defender_minutes_played), 45, defender_minutes_played)
  gd <- ifelse(is.na(goal_difference), 0, goal_difference)
  feats <- list(
    logit_z = log(z / (1 - z)),
    speed = pmin(pmax(ifelse(is.na(velocity), p$speed_default, velocity), 0), 36),
    speed_missing = as.numeric(is.na(velocity)),
    cos_angle = cos(ifelse(is.na(angle), 90, angle) * pi / 180),
    tm_close = .f(features, "tm_close", 0), tm_medium = .f(features, "tm_medium", 0),
    tm_far = .f(features, "tm_far", 0),
    def_dist = pmin(.f(features, "def_dist", 10), 10),
    def_vclose = .f(features, "def_vclose", 0), def_close = .f(features, "def_close", 0),
    gd_win = as.numeric(gd > 0), gd_lose = as.numeric(gd < 0),
    late = as.numeric(minute >= 80),
    fatigue_diff = (att - dfn) / 90
  )
  eta <- p$intercept
  for (f in p$features) {
    eta <- eta + p$coef[[f]] * (feats[[f]] - p$mean[[f]]) / p$scale[[f]]
  }
  1 / (1 + exp(-eta))
}
