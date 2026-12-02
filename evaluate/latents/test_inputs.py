"""The splicing inputs of Figure 1's tests, built from the TEST cells. Gene expression is never changed.

    real         the TEST junction reads
    contentonly  the content-only copy of the TEST file (data/make_content_only_test.py): junction usage redrawn around
                 the population usage, keeping which ATSEs have reads in each cell and their read totals
    popavg       every observed junction at its population PSI (read-weighted over the TRAIN cells): junction reads =
                 ATSE reads x population PSI
    planted_d<shift>
                 a planted change: in a random share of the cells of each cell type and animal (the planted cells),
                 the dominant junction of each listed ATSE gives up to <shift> of PSI to the second one, and the reads
                 of every observed ATSE of every cell are redrawn from the multinomial with the cell's ATSE reads

The planted cells and the redraws use fixed seeds, the same for every shift and every model. The planted ATSEs come
from a table with one row per ATSE: atse (the ATSE's code, its position among the sorted ATSE ids of var event_id),
dom_j and sec_j (the column indices of its dominant and second junction).
"""
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.io import read_elem

from common.arrays import read_csr_group

JUNCTION_READS = "mod/splicing/layers/cell_by_junction_matrix"
ATSE_READS = "mod/splicing/layers/cell_by_cluster_matrix"


def input_names(deltas) -> list:
    """The inputs of the tests, in the order of the embedding files, for the planted shifts deltas."""
    return ["real", "contentonly", "popavg"] + [f"planted_d{delta}" for delta in deltas]


class TestInputs:
    """The TEST cells' splicing inputs of one dataset, and the cell labels every embedding file carries."""

    def __init__(self, test_mdata: str, train_mdata: str, content_only_mdata: str, planted_atses: str, settings):
        """Read the TEST, TRAIN and content-only files and the planted ATSEs, and draw the planted cells. settings is
        evaluation.latents.export of config/settings.yaml."""
        self.settings = settings

        # TEST reads, and the content-only copy (same cells in the same order)
        with h5py.File(test_mdata, "r") as handle:
            self.obs, self.var = read_elem(handle["obs"]), read_elem(handle["mod/splicing/var"])
            self.junction_reads = read_csr_group(handle[JUNCTION_READS], dtype=None).astype(np.float64)
            self.atse_reads = read_csr_group(handle[ATSE_READS], dtype=None).astype(np.float64)
        with h5py.File(content_only_mdata, "r") as handle:
            self.content_only_reads = read_csr_group(handle[JUNCTION_READS], dtype=None).astype(np.float64)
            if not np.array_equal(read_elem(handle["obs"]).index.values, self.obs.index.values):
                raise ValueError("the content-only file must hold the TEST cells in the same order")

        # Read-weighted population PSI over the TRAIN cells
        with h5py.File(train_mdata, "r") as handle:
            train_junctions = read_csr_group(handle[JUNCTION_READS], dtype=None)
            train_atses = read_csr_group(handle[ATSE_READS], dtype=None)
        numerator = np.asarray(train_junctions.sum(0), np.float64).ravel()
        denominator = np.asarray(train_atses.sum(0), np.float64).ravel()
        self.population_psi = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)

        # The junctions of each ATSE, in junction order
        self.atse_codes = self.var["event_id"].astype("category").cat.codes.values.astype(np.int64)
        self.n_atses = int(self.atse_codes.max()) + 1
        self.n_cells, self.n_junctions = self.junction_reads.shape
        self.junction_order = np.argsort(self.atse_codes, kind="stable")
        self.atse_bounds = np.searchsorted(self.atse_codes[self.junction_order], np.arange(self.n_atses + 1))

        # The planted cells, and the dominant and second junction of each planted ATSE
        self.planted = self.planted_cells()
        self.atse_reads_by_junction = self.atse_reads.tocsc()        # column access for the redraws
        self.junction_reads_by_junction = self.junction_reads.tocsc()
        planted_table = pd.read_csv(planted_atses)
        self.shifts = {int(row.atse): (int(row.dom_j), int(row.sec_j)) for row in planted_table.itertuples()}
        if len(self.shifts) != settings["n_planted_atses"]:
            raise ValueError(f"{planted_atses}: {len(self.shifts)} ATSEs, expected {settings['n_planted_atses']}")

    def planted_cells(self) -> np.ndarray:
        """1 for the planted cells: a random share of the cells of each tissue | cell type and animal."""
        groups = (self.obs["tissue"].astype(str) + " | " + self.obs["broad_cell_type"].astype(str) + "||"
                  + self.obs["mouse.id"].astype(str)).values

        # In each group (in order of first appearance), a random share of its cells
        planted = np.zeros(self.n_cells, np.int64)
        rng = np.random.default_rng(self.settings["planted_cells_seed"])
        for group in pd.unique(groups):
            rows = np.flatnonzero(groups == group)
            planted[rng.permutation(rows)[: int(round(self.settings["planted_fraction"] * len(rows)))]] = 1
        return planted

    def cell_labels(self) -> dict:
        """The arrays every embedding file carries: cell ids, tissue | cell type, animal and planted (1 / 0)."""
        tissue, cell_type = self.obs["tissue"].astype(str).values, self.obs["broad_cell_type"].astype(str).values
        return dict(cells=self.obs.index.astype(str).values,
                    label=tissue + " | " + cell_type,
                    mouse=self.obs["mouse.id"].astype(str).values,
                    planted=self.planted)

    def population_average(self) -> sp.csr_matrix:
        """Junction reads with every observed junction at its population PSI."""
        rows, columns = self.atse_reads.nonzero()
        values = np.asarray(self.atse_reads[rows, columns]).ravel() * self.population_psi[columns]
        return sp.csr_matrix((values, (rows, columns)), shape=(self.n_cells, self.n_junctions))

    def planted_change(self, delta: float) -> sp.csr_matrix:
        """Junction reads with the planted change of size delta, every observed ATSE redrawn (ATSE reads kept)."""
        rng = np.random.default_rng(self.settings["redraw_seed"])
        atse_reads, junction_reads = self.atse_reads_by_junction, self.junction_reads_by_junction
        rows, columns, values = [], [], []
        for atse in range(self.n_atses):
            # The ATSE's junctions, its reads per cell and the cells observing it
            junctions = self.junction_order[self.atse_bounds[atse]:self.atse_bounds[atse + 1]]
            reads = np.asarray(atse_reads[:, junctions[0]].todense()).ravel()
            observed = np.flatnonzero(reads > 0)
            if len(observed) == 0:
                continue

            # A one-junction ATSE keeps its reads
            if len(junctions) == 1:
                rows.append(observed)
                columns.append(np.full(len(observed), junctions[0]))
                values.append(reads[observed])
                continue

            # Each observed cell's PSI, with the shift moved from the dominant to the second junction in planted cells
            psi = junction_reads[:, junctions][observed].toarray() / reads[observed, None]
            if atse in self.shifts:
                dominant = int(np.flatnonzero(junctions == self.shifts[atse][0])[0])
                second = int(np.flatnonzero(junctions == self.shifts[atse][1])[0])
                in_planted = self.planted[observed] == 1
                moved = np.minimum(delta, psi[in_planted, dominant])
                psi[in_planted, dominant] -= moved
                psi[in_planted, second] += moved

            # Multinomial redraw of the ATSE reads, one junction at a time (sequential binomials)
            remaining = reads[observed].astype(np.int64)
            remaining_psi = np.ones(len(observed))
            drawn = np.zeros((len(observed), len(junctions)), np.int64)
            for i in range(len(junctions) - 1):
                left = remaining_psi > 1e-12
                share = np.where(left, np.clip(psi[:, i] / np.where(left, remaining_psi, 1.0), 0.0, 1.0), 0.0)
                count = rng.binomial(remaining, share)
                drawn[:, i] = count
                remaining -= count
                remaining_psi -= psi[:, i]
            drawn[:, -1] = remaining

            for i, junction in enumerate(junctions):
                rows.append(observed)
                columns.append(np.full(len(observed), junction))
                values.append(drawn[:, i].astype(np.float64))

        # The redrawn reads, and a check that every ATSE kept its reads
        counts = sp.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                               shape=(self.n_cells, self.n_junctions))
        counts.eliminate_zeros()
        to_atse = sp.csr_matrix((np.ones(self.n_junctions), (np.arange(self.n_junctions), self.atse_codes)),
                                shape=(self.n_junctions, self.n_atses))
        if abs((counts @ to_atse).sum() - (self.junction_reads @ to_atse).sum()) >= 1e-6:
            raise AssertionError("the redraw changed the ATSE reads")
        return counts

    def junction_counts(self, name: str) -> sp.csr_matrix:
        """The junction reads of one input (real, contentonly, popavg or planted_d<shift>)."""
        if name == "real":
            return self.junction_reads
        if name == "contentonly":
            return self.content_only_reads
        if name == "popavg":
            return self.population_average()
        return self.planted_change(float(name.split("_d")[1]))
