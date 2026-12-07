#Gene Expression Algorithm
from collections import deque
import numpy as np


class GeneExpressionTuner:
    """
    Gene Expression Algorithm (GEA) for Coupled Translational and
    Post-Translational Regulatory Tuning in Recombinant Protein Synthesis.
    """

    FUNCTIONS = ("+", "-", "*", "/", "sat")
    TERMINALS = ("I", "E", "C", "T", "?")

    def __init__(
        self,
        pop_size=60,
        n_generations=120,
        n_genes=4,
        head_len=5,
        mutation_rate=0.08,
        is_trans_rate=0.15,
        ris_trans_rate=0.15,
        recomb_rate=0.70,
        ptm_tune_steps=12,
        seed=42,
    ):
        self.pop_size = pop_size
        self.n_generations = n_generations
        self.n_genes = n_genes
        self.head_len = head_len
        self.tail_len = head_len * (2 - 1) + 1  # Guarantees valid Karva trees
        self.gene_len = self.head_len + self.tail_len
        self.dc_len = self.tail_len             # Post-translational constant domain

        self.mutation_rate = mutation_rate
        self.is_trans_rate = is_trans_rate
        self.ris_trans_rate = ris_trans_rate
        self.recomb_rate = recomb_rate
        self.ptm_tune_steps = ptm_tune_steps
        self.rng = np.random.default_rng(seed)

    def _random_gene(self):
        head = self.rng.choice(self.FUNCTIONS + self.TERMINALS, size=self.head_len)
        tail = self.rng.choice(self.TERMINALS, size=self.tail_len)
        symbols = np.concatenate([head, tail])
        dc_constants = self.rng.uniform(-2.0, 2.0, size=self.dc_len)
        return symbols, dc_constants

    def _random_chromosome(self):
        genes_sym = []
        genes_dc = []
        for _ in range(self.n_genes):
            sym, dc = self._random_gene()
            genes_sym.append(sym)
            genes_dc.append(dc)
        return {
            "symbols": np.array(genes_sym, dtype="<U4"),
            "dc": np.array(genes_dc, dtype=float),
        }

    @staticmethod
    def _clone(chrom):
        return {"symbols": chrom["symbols"].copy(), "dc": chrom["dc"].copy()}

    # -----------------------------------------------------------------
    # Phase 1: Transcription & Translation (Karva K-Expression Decoding)
    # -----------------------------------------------------------------
    def decode_gene(self, symbols, dc_values):
        """Translate linear genotype into an active Expression Tree phenotype."""
        nodes = []
        queue = deque([0])
        next_idx = 1
        dc_ptr = 0

        while queue:
            idx = queue.popleft()
            sym = str(symbols[idx])
            if sym in self.FUNCTIONS:
                left, right = next_idx, next_idx + 1
                next_idx += 2
                queue.extend([left, right])
                nodes.append((sym, left, right, 0.0))
            else:
                c_val = float(dc_values[dc_ptr % len(dc_values)]) if sym == "?" else 0.0
                if sym == "?":
                    dc_ptr += 1
                nodes.append((sym, -1, -1, c_val))
        return nodes

    @staticmethod
    def evaluate_tree(nodes, env):
        """Vectorized bottom-up evaluation of a translated Expression Tree."""
        n_nodes = len(nodes)
        n_samples = len(env["I"])
        vals = np.zeros((n_nodes, n_samples), dtype=float)

        for idx in range(n_nodes - 1, -1, -1):
            sym, left, right, c_val = nodes[idx]
            if sym == "?":
                vals[idx] = c_val
            elif sym in env:
                vals[idx] = env[sym]
            elif sym == "+":
                vals[idx] = vals[left] + vals[right]
            elif sym == "-":
                vals[idx] = vals[left] - vals[right]
            elif sym == "*":
                vals[idx] = vals[left] * vals[right]
            elif sym == "/":
                denom = np.where(np.abs(vals[right]) < 1e-6, 1.0, vals[right])
                vals[idx] = vals[left] / denom
            elif sym == "sat":
                vals[idx] = vals[left] / (1.0 + np.abs(vals[right]) + np.abs(vals[left]))

        return np.clip(vals[0], -15.0, 15.0)

    def tree_to_formula(self, nodes, idx=0):
        """Render decoded phenotype tree as a human-readable equation."""
        sym, left, right, c_val = nodes[idx]
        if sym == "?":
            return f"{c_val:.2f}"
        if sym not in self.FUNCTIONS:
            return sym
        l_str = self.tree_to_formula(nodes, left)
        r_str = self.tree_to_formula(nodes, right)
        if sym == "sat":
            return f"sat({l_str}, {r_str})"
        return f"({l_str} {sym} {r_str})"

    # -----------------------------------------------------------------
    # Phase 2: GEP Genetic Operators (Mutation, IS/RIS Transposition, Crossover)
    # -----------------------------------------------------------------
    def _mutate(self, chrom):
        for g in range(self.n_genes):
            for pos in range(self.gene_len):
                if self.rng.random() < self.mutation_rate:
                    if pos < self.head_len:
                        chrom["symbols"][g, pos] = self.rng.choice(
                            self.FUNCTIONS + self.TERMINALS
                        )
                    else:
                        chrom["symbols"][g, pos] = self.rng.choice(self.TERMINALS)

            dc_mask = self.rng.random(self.dc_len) < self.mutation_rate
            chrom["dc"][g] = np.clip(
                chrom["dc"][g] + dc_mask * self.rng.normal(0.0, 0.25, size=self.dc_len),
                -3.0,
                3.0,
            )

    def _is_transposition(self, chrom):
        """Insertion Sequence transposition into the head (preserving root)."""
        if self.rng.random() >= self.is_trans_rate:
            return
        g = int(self.rng.integers(0, self.n_genes))
        frag_len = int(self.rng.integers(1, min(4, self.head_len)))
        src = int(self.rng.integers(0, self.gene_len - frag_len + 1))
        dst = int(self.rng.integers(1, self.head_len))

        fragment = chrom["symbols"][g, src : src + frag_len].copy()
        head = chrom["symbols"][g, : self.head_len]
        new_head = np.concatenate([head[:dst], fragment, head[dst:]])[: self.head_len]
        chrom["symbols"][g, : self.head_len] = new_head

    def _ris_transposition(self, chrom):
        """Root Insertion Sequence transposition starting at a function symbol."""
        if self.rng.random() >= self.ris_trans_rate:
            return
        g = int(self.rng.integers(0, self.n_genes))
        head = chrom["symbols"][g, : self.head_len]
        func_positions = [i for i, s in enumerate(head) if str(s) in self.FUNCTIONS]
        if not func_positions:
            return

        start = int(self.rng.choice(func_positions))
        frag_len = int(self.rng.integers(1, self.head_len - start + 1))
        fragment = head[start : start + frag_len].copy()
        new_head = np.concatenate([fragment, head])[: self.head_len]
        chrom["symbols"][g, : self.head_len] = new_head

    def _recombine(self, p1, p2):
        c1, c2 = self._clone(p1), self._clone(p2)
        if self.rng.random() < self.recomb_rate:
            g = int(self.rng.integers(0, self.n_genes))
            cut = int(self.rng.integers(1, self.gene_len))
            c1["symbols"][g, cut:], c2["symbols"][g, cut:] = (
                p2["symbols"][g, cut:].copy(),
                p1["symbols"][g, cut:].copy(),
            )
            dc_cut = int(self.rng.integers(1, self.dc_len))
            c1["dc"][g, dc_cut:], c2["dc"][g, dc_cut:] = (
                p2["dc"][g, dc_cut:].copy(),
                p1["dc"][g, dc_cut:].copy(),
            )
        return c1, c2

    # -----------------------------------------------------------------
    # Phase 3: Post-Translational Numerical Constant Tuning
    # -----------------------------------------------------------------
    def _post_translational_tune(self, chrom, fitness_fn, current_fit):
        """
        Fine-tune the translated phenotype's Dc kinetic constants via local
        hill-climbing without altering the underlying expression tree topology.
        """
        best_chrom = self._clone(chrom)
        best_fit = current_fit

        for _ in range(self.ptm_tune_steps):
            candidate = self._clone(best_chrom)
            g = int(self.rng.integers(0, self.n_genes))
            idx = int(self.rng.integers(0, self.dc_len))
            candidate["dc"][g, idx] = np.clip(
                candidate["dc"][g, idx] + self.rng.normal(0.0, 0.12), -3.0, 3.0
            )
            cand_fit = fitness_fn(candidate)
            if cand_fit > best_fit:
                best_fit = cand_fit
                best_chrom = candidate

        return best_chrom, best_fit

    def optimize(self, fitness_fn):
        population = [self._random_chromosome() for _ in range(self.pop_size)]
        fitness = np.array([fitness_fn(ind) for ind in population], dtype=float)

        best_idx = int(np.argmax(fitness))
        best_chrom = self._clone(population[best_idx])
        best_fit = float(fitness[best_idx])
        history = [(0, best_fit, float(np.mean(fitness)))]

        for gen in range(1, self.n_generations + 1):
            # Elitism: preserve top 2 individuals
            elite_order = np.argsort(fitness)[::-1]
            next_pop = [
                self._clone(population[elite_order[0]]),
                self._clone(population[elite_order[1]]),
            ]

            while len(next_pop) < self.pop_size:
                # Tournament selection (size 3)
                t1 = self.rng.choice(self.pop_size, size=3, replace=False)
                t2 = self.rng.choice(self.pop_size, size=3, replace=False)
                p1 = population[t1[int(np.argmax(fitness[t1]))]]
                p2 = population[t2[int(np.argmax(fitness[t2]))]]

                c1, c2 = self._recombine(p1, p2)
                for child in (c1, c2):
                    self._mutate(child)
                    self._is_transposition(child)
                    self._ris_transposition(child)
                    if len(next_pop) < self.pop_size:
                        next_pop.append(child)

            population = next_pop
            fitness = np.array([fitness_fn(ind) for ind in population], dtype=float)

            # Apply post-translational constant tuning to top 3 phenotypes
            top_indices = np.argsort(fitness)[::-1][:3]
            for idx in top_indices:
                tuned_ind, tuned_fit = self._post_translational_tune(
                    population[idx], fitness_fn, fitness[idx]
                )
                population[idx] = tuned_ind
                fitness[idx] = tuned_fit

            curr_best_idx = int(np.argmax(fitness))
            if fitness[curr_best_idx] > best_fit:
                best_fit = float(fitness[curr_best_idx])
                best_chrom = self._clone(population[curr_best_idx])

            history.append((gen, best_fit, float(np.mean(fitness))))

        return best_chrom, best_fit, history


# =====================================================================
# Example: Recombinant Protein Expression Pipeline Tuning
# =====================================================================
if __name__ == "__main__":
    # Bioreactor operating states (8 induction & cellular stress regimes)
    # I: Inducer level, E: ATP energy availability,
    # C: Chaperone capacity, T: Normalized thermal stress
    bioreactor_env = {
        "I": np.array([0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.00]),
        "E": np.array([0.95, 0.90, 0.82, 0.75, 0.65, 0.55, 0.45, 0.40]),
        "C": np.array([0.85, 0.80, 0.75, 0.65, 0.55, 0.45, 0.35, 0.30]),
        "T": np.array([0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.70, 0.75]),
    }

    gea = GeneExpressionTuner(
        pop_size=60,
        n_generations=100,
        n_genes=4,
        head_len=5,
        ptm_tune_steps=15,
        seed=42,
    )

    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -10.0, 10.0)))

    def decode_kinetic_rates(chrom):
        """Map the 4 translated genes to bounded biological rate constants."""
        trees = [
            gea.decode_gene(chrom["symbols"][g], chrom["dc"][g])
            for g in range(4)
        ]
        raw = [gea.evaluate_tree(tree, bioreactor_env) for tree in trees]

        r_rbs = 0.05 + 0.95 * _sigmoid(raw[0])       # Translational initiation [0.05, 1.00]
        c_cai = 0.10 + 0.90 * _sigmoid(raw[1])       # Translational elongation [0.10, 1.00]
        k_ptm = 0.05 + 0.95 * _sigmoid(raw[2])       # Post-translational folding [0.05, 1.00]
        gamma_deg = 0.02 + 0.58 * _sigmoid(raw[3])   # Proteasomal degradation [0.02, 0.60]
        return trees, r_rbs, c_cai, k_ptm, gamma_deg

    def simulate_expression_metrics(chrom):
        _, r_rbs, c_cai, k_ptm, gamma_deg = decode_kinetic_rates(chrom)
        I = bioreactor_env["I"]
        E = bioreactor_env["E"]
        C = bioreactor_env["C"]
        T = bioreactor_env["T"]

        # Nascent polypeptide synthesis flux (stalls if RBS outpaces ATP energy E)
        j_trans = 2.4 * r_rbs * c_cai * I * (1.0 - 0.35 * r_rbs * (1.0 - E))

        # Chaperone-assisted post-translational folding & modification capacity
        k_fold = k_ptm * C * (1.0 - 0.30 * T)
        fold_eff = k_fold / (k_fold + 0.35 * j_trans + gamma_deg)

        active_protein = (j_trans * fold_eff) / (0.15 + 0.50 * gamma_deg)
        misfolded_burden = j_trans * (1.0 - fold_eff) * (1.0 - 0.60 * gamma_deg)
        metabolic_cost = 1.8 * (r_rbs * c_cai) ** 2 + 1.2 * (k_ptm ** 2)

        score = float(np.mean(10.0 * active_protein - 6.5 * misfolded_burden - metabolic_cost))
        return score, active_protein, misfolded_burden, fold_eff

    best_chrom, best_score, history = gea.optimize(
        lambda ind: simulate_expression_metrics(ind)[0]
    )

    trees, r_rbs, c_cai, k_ptm, gamma_deg = decode_kinetic_rates(best_chrom)
    _, active_prot, misfolded, fold_eff = simulate_expression_metrics(best_chrom)

    print("=== Gene Expression Algorithm Evolution Trajectory ===")
    for idx in np.linspace(0, len(history) - 1, 5, dtype=int):
        gen, g_best, g_mean = history[idx]
        print(f"Generation {gen:3d} | Population Mean: {g_mean:6.2f} | Best Score: {g_best:6.2f}")

    module_names = [
        "Gene 1 (Translational Initiation - RBS)",
        "Gene 2 (Translational Elongation - CAI)",
        "Gene 3 (Post-Translational Folding - PTM)",
        "Gene 4 (Post-Translational Degradation)",
    ]
    print("\n=== Translated Genotype-to-Phenotype Control Laws ===")
    for g_idx, name in enumerate(module_names):
        karva_str = " ".join(best_chrom["symbols"][g_idx])
        formula = gea.tree_to_formula(trees[g_idx])
        print(f"{name}")
        print(f"  Karva Genotype : [{karva_str}]")
        print(f"  Phenotype Law  : {formula}")

    print("\n=== Tuned Bioprocess Summary (Mean Across Operating Regimes) ===")
    print(f"RBS Initiation Rate (r_RBS)    : {np.mean(r_rbs):.3f}")
    print(f"Codon Elongation Index (c_CAI) : {np.mean(c_cai):.3f}")
    print(f"PTM Folding Rate (k_PTM)       : {np.mean(k_ptm):.3f}")
    print(f"Degradation Rate (gamma_deg)   : {np.mean(gamma_deg):.3f}")
    print(f"Folding Efficiency             : {np.mean(fold_eff) * 100:.1f}%")
    print(f"Active Folded Protein Yield    : {np.mean(active_prot):.3f} g/L")
    print(f"Misfolded Aggregate Burden     : {np.mean(misfolded):.3f} g/L")
    print(f"Net Optimization Score         : {best_score:.2f}")