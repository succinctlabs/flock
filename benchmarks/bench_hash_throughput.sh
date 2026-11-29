#!/usr/bin/env bash
# Regenerate the README's hash proving-throughput matrix.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG2S="${LOG2S:-10 12 14 16 18}"
RUNS="${RUNS:-3}"

if [[ -z "${MT_THREADS:-}" ]]; then
	case "$(uname -s)" in
		Darwin)
			MT_THREADS="$(sysctl -n hw.perflevel0.physicalcpu)"
			;;
		Linux)
			MT_THREADS="$(lscpu -p=SOCKET,CORE | awk -F, '!/^#/ { print $1 "," $2 }' | sort -u | wc -l)"
			;;
		*)
			MT_THREADS="$(getconf _NPROCESSORS_ONLN)"
			;;
	esac
fi

[[ "$MT_THREADS" =~ ^[1-9][0-9]*$ ]] || {
	echo "MT_THREADS must be a positive integer, got '$MT_THREADS'" >&2
	exit 1
}
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || {
	echo "RUNS must be a positive integer, got '$RUNS'" >&2
	exit 1
}

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
results="$work/results.tsv"

run_bench() {
	local threads="$1"
	echo
	echo "=== hash throughput: ${threads} thread(s), batches 2^[${LOG2S}] ==="
	# One process per batch size: the scratch pool keeps the buffers of
	# earlier (smaller) sizes resident, which pushed the largest SHA-256 batch
	# into memory pressure (2^18: 2.4 s in a shared process vs 0.82 s alone on
	# a 36 GiB M4 Max).
	for log2 in $LOG2S; do
		(
			cd "$ROOT"
			RAYON_NUM_THREADS="$threads" \
				HASH_BENCH_LOG2S="$log2" \
				HASH_BENCH_RUNS="$RUNS" \
				cargo bench --bench hash_throughput
		) 2>&1 | tee -a "$work/run-${threads}.log"
	done
	awk -F '\t' '$1 == "RESULT"' "$work/run-${threads}.log" >> "$results"
}

run_bench "$MT_THREADS"
if [[ "$MT_THREADS" != "1" ]]; then
	run_bench 1
fi

lookup() {
	local hash="$1" batch="$2" threads="$3"
	awk -F '\t' \
		-v hash="$hash" -v batch="$batch" -v threads="$threads" \
		'$1 == "RESULT" && $2 == hash && $3 == batch && $4 == threads {
			found = 1
			printf "%.1f", $6 / 1000
			exit
		}
		END { if (!found) exit 1 }' "$results"
}

echo
echo "Throughput in thousands of hashes per second (k hashes/s; higher is better)."
echo "| Hash | Batch | 1T | ${MT_THREADS}T |"
echo "|---|---:|---:|---:|"
for hash_spec in "sha2:SHA-256" "blake3:BLAKE3" "minishake128:MiniSHAKE128"; do
	hash="${hash_spec%%:*}"
	label="${hash_spec#*:}"
	for log2 in $LOG2S; do
		batch="$((1 << log2))"
		st="$(lookup "$hash" "$batch" 1)"
		mt="$(lookup "$hash" "$batch" "$MT_THREADS")"
		printf '| %s | %s | %s | %s |\n' \
			"$label" "$batch" "$st" "$mt"
	done
done
