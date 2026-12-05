PY ?= python
export PYTHONPATH := src
export OPENBLAS_NUM_THREADS ?= 1
export OMP_NUM_THREADS ?= 1

run:         ## end-to-end on seeded synthetic sample data (~20 s; hard limit 180 s)
	$(PY) -W ignore -m illiq run --seed 42 --out out/

test:
	$(PY) -m pytest -q tests/

bench:       ## writes out/bench.json (main + scaling runs)
	$(PY) -W ignore -m illiq bench --part main --seed 42 --out out/bench.json
	$(PY) -W ignore -m illiq bench --part robust --seed 42 --out out/bench.json
	$(PY) -W ignore -m illiq bench --part scale --n-bonds 400 --reps 3 --out out/bench.json
	$(PY) -W ignore -m illiq bench --part scale --n-bonds 1500 --reps 3 --out out/bench.json
	$(PY) -W ignore -m illiq bench --part scale --n-bonds 5000 --reps 1 --out out/bench.json

time-run:
	@/usr/bin/time -p $(MAKE) run

wordcount:
	@wc -w SUBMISSION.md
	@test `wc -w < SUBMISSION.md` -le 780 || (echo "SUBMISSION.md too long"; exit 1)

check-layout:
	@test -f README.md -a -f SUBMISSION.md -a -f Dockerfile -a -d src -a -d tests && echo layout OK
