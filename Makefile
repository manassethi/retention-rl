# Rebuild everything from data/raw to report/main.pdf with `make all`.
# Without GNU make, the same targets run with: python -m retention_rl.run <target>
# Use the project's virtual environment (activate .venv first, or pass PYTHON=...).

PYTHON ?= python
RUN = $(PYTHON) -m

.PHONY: all data panel fit validate q1 q2 q3 q4 figures tables report pdf test clean-report

all: data panel fit validate q1 q2 q3 q4 tables test pdf

data:
	$(RUN) retention_rl.data.load extract
	$(RUN) retention_rl.data.load inspect
	$(RUN) retention_rl.data.cohort union
	$(RUN) retention_rl.data.cohort cohort
	$(RUN) retention_rl.data.cohort logs

panel:
	$(RUN) retention_rl.data.panel build
	$(RUN) retention_rl.data.discount_check

fit:
	$(RUN) retention_rl.models.cancellation
	$(RUN) retention_rl.models.engagement
	$(RUN) retention_rl.models.logging_policy

validate:
	$(RUN) retention_rl.experiments.validate

q1:
	$(RUN) retention_rl.experiments.q1_sweeps

# Q2 uses the best learned policies saved by Q1
q2: q1
	$(RUN) retention_rl.experiments.q2_compare

q3:
	$(RUN) retention_rl.experiments.q3_sensitivity

q4:
	$(RUN) retention_rl.models.continuous
	$(RUN) retention_rl.experiments.q4_dqn

# each experiment writes its own figures
figures: validate q1 q2 q3 q4

tables:
	$(RUN) retention_rl.tables

report: tables pdf

pdf:
	$(RUN) retention_rl.run pdf

test:
	$(RUN) pytest -q

clean-report:
	cd report && rm -f *.aux *.log *.out *.toc *.fls *.fdb_latexmk *.synctex.gz
