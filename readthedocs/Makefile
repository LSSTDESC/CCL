# Minimal makefile for Sphinx documentation
#

# You can set these variables from the command line.
# -q: print only warnings and errors (use `make html Q=` for the full log).
# -j auto: read sources in parallel.
Q            ?= -q
SPHINXOPTS   ?= $(Q) -j auto
SPHINXBUILD   = python3 -msphinx
SPHINXPROJ    = CCL
SOURCEDIR     = .
BUILDDIR      = _build

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

.PHONY: help Makefile

generate-api: ./apidoc.sh
	bash $<
.PHONY: html
html: generate-api
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Same as html, but any warning fails the build (for CI / before a PR).
.PHONY: strict
strict: generate-api
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) -W --keep-going $(O)

clean-api:
	rm -rf api/*.rst
.PHONY: clean
clean: clean-api
	@$(SPHINXBUILD) -M clean "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
