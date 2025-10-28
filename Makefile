all: reports/xd_jaime_barrio.pdf

reports/xd_jaime_barrio.pdf: reports/xd_jaime_barrio.Rmd
	Rscript -e "rmarkdown::render('reports/xd_jaime_barrio.Rmd', param=list(args=3))"
