"""
Analysis tools for the BSF simulations (same steps as test.ipynb, as importable functions).

In a notebook:
    from sim_tools import *
    plot_medians()
    sid_list = find_largest_galaxies()
    plot_largest_galaxy_3panel(sid_list)

From the command line (figures are saved to ./figures):
    python sim_tools.py medians fstar
    python sim_tools.py all
"""

from pathlib import Path
from collections import defaultdict
import glob
import h5py
import numpy as np
import matplotlib.pyplot as plt
import illustris_python as il
from scipy.stats import binned_statistic

# ------------------------------------------------------------------------
# Settings

data  = Path("/lustre/work/egaraldi/BSF/new_thnort_lcdm")
path1 = "/lustre/work/egaraldi/BSF/new_thnort_lcdm/output"
path2 = "/lustre/work/egaraldi/BSF/pmf/output"
path3 = "/lustre/work/egaraldi/BSF/B_0_2_nB_2_0_box_55_512_eta_0_5_newsnaps/output"
path4 = "/lustre/work/egaraldi/BSF/B_0_2_nB_2_box_55_512_eta_10000_z_1090_newsnaps/output"

PATH_LIST = [path1, path2, path3, path4]
VALID_Z   = [20,15,12,10,9,8,7,6,5,4]

# Slab (in z) used by the projection plots
MIN_Z = 30000
MAX_Z = 40000

# Cosmic baryon fraction
F_B_COSMIC = 0.154

# Largest Group_M_Crit200 found across the simulations (1e10 Msun/h)
MAX_HALO_MASS = 355.12408

# Where save_fig writes plots
FIG_DIR = Path("figures")

# ------------------------------------------------------------------------
# Snapshots and redshifts

_snaps = {}   # path -> (Nfiles, z_list), filled the first time a path is asked for
_Lbox  = None

def print_redshifts(path:str, Nsnaps) -> list:
    z_list = []

    for n in range(Nsnaps):
        # Catches missing files and appends None in their place
        matches = glob.glob(f"{path}/snapdir_{n:03d}/snap_*.0.hdf5")
        if not matches:
            z_list.append(None)
            continue

        # Appends redshifts
        with h5py.File(matches[0], "r") as snapfile:
            z = snapfile['Header'].attrs['Redshift']
            z_list.append(z)
    return z_list

def snap_info(path:str):
    # Number of snapshots and their redshifts for one simulation (read once, then cached)
    if path not in _snaps:
        Nfiles       = len(glob.glob(f"{path}/snapdir_*"))
        _snaps[path] = (Nfiles, print_redshifts(path, Nfiles))

    return _snaps[path]

def show_redshifts(path_list=PATH_LIST):
    for idx, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)
        print(f"path{idx+1}")

        for i, z in enumerate(z_list):
            if z is None:
                print(f"File {i+1}: skipping file")
            else:
                print(f"File {i+1}: {z:.1f}")

def get_lbox(path:str=path2):
    # Box size (same for every simulation), read from the first snapshot found
    global _Lbox

    if _Lbox is None:
        first_snap = sorted(glob.glob(f"{path}/snapdir_*/snap_*.0.hdf5"))[0]
        with h5py.File(first_snap, "r") as snapfile:
            _Lbox = snapfile['Header'].attrs['BoxSize']

    return _Lbox

def shift_centre(positions, centre, Lbox=None):
    # Centre positions on centre, wrapping across the periodic box
    if Lbox is None:
        Lbox = get_lbox()

    new_positions = positions - centre

    new_positions[new_positions < -Lbox/2] += Lbox
    new_positions[new_positions >= Lbox/2] -= Lbox

    return new_positions

# ------------------------------------------------------------------------
# Small helpers

def save_fig(fig, name:str, save:bool):
    if save:
        FIG_DIR.mkdir(exist_ok=True)
        fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")

def finish_fig(fig, name:str, save:bool, show:bool):
    # Save and/or show a figure, then free its memory
    save_fig(fig, name, save)

    if show:
        plt.show()
    else:
        plt.close(fig)

def binned_median(x, y, bins):
    # Median and 16th/84th percentiles of y in bins of x
    med, _, _ = binned_statistic(x, y, statistic='median', bins=bins)
    lo, _, _  = binned_statistic(x, y, statistic=lambda v: np.percentile(v, 16), bins=bins)
    hi, _, _  = binned_statistic(x, y, statistic=lambda v: np.percentile(v, 84), bins=bins)

    return med, lo, hi

def resolved_halos(path:str, n:int):
    # Halo, gas and stellar masses (Msun/h) of resolved halos in one snap, or None if there are none
    try:
        group_data = il.groupcat.loadHalos(path, n, fields=['GroupMassType', 'Group_M_Crit200'])

    except FileNotFoundError:
        print(f"WARNING: File missing for snap {n:03d}")
        return None

    # Skips snaps with no halos
    if group_data['count'] == 0:
        return None

    # Resolved halos only
    total_mass = group_data['Group_M_Crit200'] * 1e10
    gmt        = group_data['GroupMassType']   * 1e10
    resolved   = (total_mass > 1e9) & (gmt[:, 4] > 0)

    if resolved.sum() == 0:
        return None

    return dict(total_mass   = total_mass[resolved],
                gas_mass     = gmt[:, 0][resolved],
                stellar_mass = gmt[:, 4][resolved])

def plot_median_lines(median_list, centres, valid_z, n_sims, xlabel, ylabel, title, name, save, show,
                      xlim=[9, 12], ylim=None, logy=False):
    # One figure per redshift, one line (+ 16-84% band) per simulation
    colors = plt.cm.tab10(np.arange(n_sims))

    for z in valid_z:
        in_z = [e for e in median_list if e[1] == z]
        if not in_z:
            continue

        fig, ax = plt.subplots(figsize=(8,6))

        for sim, _, med, lo, hi in in_z:
            ax.plot(centres, med, color=colors[sim], lw=2, label=f'Sim {sim+1}')
            ax.fill_between(centres, lo, hi, color=colors[sim], alpha=0.15)

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title.format(z=z))

        if logy:
            ax.set_yscale("log")
        ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)

        ax.legend()
        finish_fig(fig, name.format(z=z), save, show)

# ------------------------------------------------------------------------
# Medians as a function of halo mass

def plot_medians(path_list=PATH_LIST, valid_z=VALID_Z, save=False, show=True):
    # Median of f_b^halo / f_b^cosmic as a function of halo mass
    bins    = np.linspace(9, 12, 21)
    centres = 0.5 * (bins[:-1] + bins[1:])

    median_list = []

    for sim, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)

        for n in range(Nfiles):
            if z_list[n] is None:
                continue

            halos = resolved_halos(path, n)
            if halos is None:
                continue

            baryon_mass = halos['gas_mass'] + halos['stellar_mass']
            f_ratio     = (baryon_mass / halos['total_mass']) / F_B_COSMIC

            med, lo, hi = binned_median(np.log10(halos['total_mass']), f_ratio, bins)
            median_list.append((sim, round(z_list[n]), med, lo, hi))

    plot_median_lines(median_list, centres, valid_z, len(path_list),
                      xlabel = '$log10(M_{halo})$',
                      ylabel = r'$f^{\rm halo}_b / f^{\rm cosmic}_b$',
                      title  = "Medians of baryon fraction as a function of halo mass at redshift {z}",
                      name   = "median_redshift-{z}",
                      save   = save, show = show, ylim = [0, 8])

    return median_list

def plot_fstar_medians(path_list=PATH_LIST, valid_z=VALID_Z, save=False, show=True):
    # Median stellar fraction f* = M*/M_halo as a function of halo mass ("plotting like paper")
    bins    = np.linspace(9, 12, 21)
    centres = 0.5 * (bins[:-1] + bins[1:])

    fstar_list = []

    for sim, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)

        for n in range(Nfiles):
            if z_list[n] is None:
                continue

            halos = resolved_halos(path, n)
            if halos is None:
                continue

            f_star = halos['stellar_mass'] / halos['total_mass']

            med, lo, hi = binned_median(np.log10(halos['total_mass']), f_star, bins)
            fstar_list.append((sim, round(z_list[n]), med, lo, hi))

    plot_median_lines(fstar_list, centres, valid_z, len(path_list),
                      xlabel = '$log10(M_{halo})$',
                      ylabel = r'$f^* = M_*/M_{halo}$',
                      title  = "Median stellar to halo mass ratio as a function of halo mass at redshift {z}",
                      name   = "fstar_median_redshift-{z}",
                      save   = save, show = show, logy = True)

    return fstar_list

# ------------------------------------------------------------------------
# Whole box projections

def plot_dm_gas(path_list=[path1], valid_z=[20,15,12,10,8,6,5,4], min_z=MIN_Z, max_z=MAX_Z, save=False, show=True):
    # Dark matter and gas mass in a slab, side by side
    for i, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)

        # DM mass constant across snaps
        first_snap = sorted(glob.glob(f"{path}/snapdir_*/snap_*.0.hdf5"))[0]
        with h5py.File(first_snap, "r") as snapfile:
            dm_mass = snapfile['Header'].attrs['MassTable'][1] * 1e10

        for n in range(Nfiles):
            # Only plot the redshifts we care about
            if z_list[n] is None or round(z_list[n]) not in valid_z:
                continue

            try:
                # Datasets
                gas_data = il.snapshot.loadSubset(path, n, 0, fields=['Coordinates', 'Masses'])
                dm_data  = il.snapshot.loadSubset(path, n, 1, fields=['Coordinates'])

            except FileNotFoundError:
                print(f"Could not find snap {n:03d} for simulation {i+1}. Skipping...")
                continue

            # Masking
            gas_mask = (gas_data['Coordinates'][:, 2] >= min_z) & (gas_data['Coordinates'][:, 2] < max_z)
            dm_mask  = (dm_data[:, 2] >= min_z) & (dm_data[:, 2] < max_z)

            fig, ax = plt.subplots(1, 2, figsize=(15,8))
            h_gas, _, _    = np.histogram2d(gas_data['Coordinates'][gas_mask, 0], gas_data['Coordinates'][gas_mask, 1], bins=200, weights=gas_data['Masses'][gas_mask])
            h_dm_tmp, _, _ = np.histogram2d(dm_data[dm_mask, 0], dm_data[dm_mask, 1], bins=200)
            h_dm           = h_dm_tmp * dm_mass

            ax[0].imshow(np.log10(h_dm.T + 1), origin='lower')
            ax[1].imshow(np.log10(h_gas.T + 1), origin='lower')

            ax[0].set_title(f"Dark matter mass, for Simulation {i+1}, redshift {z_list[n]:.1f}")
            ax[1].set_title(f"Gas mass, for Simulation {i+1}, redshift {z_list[n]:.1f}")

            ax[0].set_axis_off()
            ax[1].set_axis_off()

            plt.tight_layout()
            finish_fig(fig, f"dm_gas_sim{i+1}_z{round(z_list[n])}", save, show)

def plot_mf_box(path_list=PATH_LIST, valid_z=[20,15,12,10,8,6,5,4], slab=False, min_z=MIN_Z, max_z=MAX_Z, save=False, show=True):
    # Magnetic field magnitude projected through the whole box (or only the slab, with slab=True)
    Lbox = get_lbox()

    for i, path in enumerate(path_list):
        print(f"Plotting Simulation {i+1}")
        Nfiles, z_list = snap_info(path)

        for n in range(Nfiles):
            if z_list[n] is None or round(z_list[n]) not in valid_z:
                continue

            try:
                gas_data = il.snapshot.loadSubset(path, n, 0, fields=['Coordinates', 'MagneticField'])
                coords   = gas_data['Coordinates']
                mf_mag   = np.linalg.norm(gas_data['MagneticField'], axis=1) # Magnitude of magnetic field

            except FileNotFoundError:
                print(f"Could not find snap {n:03d} for simulation {i+1}. Skipping...")
                continue

            # Mask
            if slab:
                mask   = (coords[:, 2] >= min_z) & (coords[:, 2] < max_z)
                coords = coords[mask]
                mf_mag = mf_mag[mask]

            # Plotting
            fig, ax = plt.subplots(figsize=(8,8))

            h, _, _ = np.histogram2d(coords[:, 0], coords[:, 1], bins=300, weights=mf_mag)
            ax.imshow(np.log10(h.T + 1), origin="lower", aspect="auto", extent=(0, Lbox, 0, Lbox), cmap='viridis')

            ax.set_title(f"Magnetic Field magnitude plot for Simulation {i+1}, redshift {round(z_list[n], 2)}")

            ax.set_axis_off()
            finish_fig(fig, f"mf_box_sim{i+1}_z{round(z_list[n])}", save, show)

# ------------------------------------------------------------------------
# Largest galaxy

def find_largest_galaxies(path_list=PATH_LIST):
    # Subhalo id of the largest galaxy (by stellar mass) for each simulation, indexed by redshift
    sid_list = [{} for _ in path_list]

    for i, path in enumerate(path_list):
        Nfiles, redshifts = snap_info(path)

        for n in range(Nfiles):
            if redshifts[n] is None:
                continue

            try:
                subhalo_data = il.groupcat.loadSubhalos(path, n, fields=['SubhaloMassType'])
                stellar      = subhalo_data[:, 4]

            except FileNotFoundError:
                print(f"Snap_{n:03d} not found")
                continue

            except (KeyError, IndexError, TypeError):
                print(f"Field not found in snap_{n:03d}. Skipping...")
                continue

            sid_list[i][round(redshifts[n])] = np.argmax(stellar)

    return sid_list

def largest_galaxies(sid_list, path_list=PATH_LIST):
    # Yields (sim, z, snap, subhalo_id) for the largest galaxy of every snap in sid_list
    for i, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)

        for n in range(Nfiles):
            if z_list[n] is None or round(z_list[n]) not in sid_list[i]:
                continue

            z = round(z_list[n])
            yield i, z, n, sid_list[i][z]

def load_galaxy(path:str, n:int, subhalo_id:int):
    # Gas and stars of one subhalo, centred on the galaxy, plus its masses for the info box
    subhalo_data = il.groupcat.loadSubhalos(path, n, fields=['SubhaloPos', 'SubhaloMassInRadType', 'SubhaloGrNr'])
    group_data   = il.groupcat.loadHalos(path, n, fields=['Group_M_Crit200'])
    grnr         = subhalo_data['SubhaloGrNr'][subhalo_id]

    gas   = il.snapshot.loadSubhalo(path, n, subhalo_id, 0, fields=['Coordinates', 'Masses', 'MagneticField'])
    stars = il.snapshot.loadSubhalo(path, n, subhalo_id, 4, fields=['Coordinates', 'Masses'])

    # Centering galaxy
    centre               = subhalo_data['SubhaloPos'][subhalo_id]
    gas['Coordinates']   = shift_centre(gas['Coordinates'], centre)
    stars['Coordinates'] = shift_centre(stars['Coordinates'], centre)

    info = dict(halo_mass    = group_data[grnr] * 1e10,
                stellar_mass = subhalo_data['SubhaloMassInRadType'][subhalo_id, 4] * 1e10,
                gas_mass     = subhalo_data['SubhaloMassInRadType'][subhalo_id, 0] * 1e10,
                centre       = centre)

    return gas, stars, info

def plot_largest_galaxy_mf(sid_list, path_list=PATH_LIST, shared_scale=True, rng_gas=[[-100, 100], [-100, 100]],
                           save=False, show=True):
    # Magnetic field of the largest galaxy; shared_scale=True gives every simulation the same colour scale at each redshift
    hist_dict = {}   # (sim, z) -> log10 histogram
    z_limits  = {}   # z        -> [vmin, vmax] shared by every simulation at that z

    # Pass 1: build the histograms and record the colour scale for each redshift
    for i, z, n, subhalo_id in largest_galaxies(sid_list, path_list):
        try:
            gas, _, _ = load_galaxy(path_list[i], n, subhalo_id)
            mf_data   = np.linalg.norm(gas['MagneticField'], axis=1)

        except (KeyError, FileNotFoundError) as e:
            print(f"Warning: {e} error has occured for sim {i+1}, snap_{n:03d}")
            continue

        h_gas, _, _       = np.histogram2d(gas['Coordinates'][:, 0], gas['Coordinates'][:, 1], weights=mf_data, bins=150, range=rng_gas)
        log_gas           = np.log10(h_gas + 1)
        hist_dict[(i, z)] = log_gas

        # Widen this redshift's colour scale to cover every simulation
        lo, hi = log_gas.min(), log_gas.max()
        if z in z_limits:
            z_limits[z] = [min(z_limits[z][0], lo), max(z_limits[z][1], hi)]
        else:
            z_limits[z] = [lo, hi]

    # Pass 2: plot
    for (i, z) in sorted(hist_dict, key=lambda k: (-k[1], k[0])):
        vmin, vmax = z_limits[z] if shared_scale else (None, None)

        fig, ax = plt.subplots(figsize=(8,8), dpi=60)

        im0 = ax.imshow(hist_dict[(i, z)].T, origin="lower", cmap="viridis", extent=np.ravel(rng_gas), vmin=vmin, vmax=vmax)
        fig.colorbar(im0, ax=ax)

        ax.set_title(f"Magnetic field magnitude for largest galaxy for Simulation {i+1}, redshift {z}")
        ax.set_axis_off()

        plt.tight_layout()
        tag = "_shared_scale" if shared_scale else ""
        finish_fig(fig, f"largest_galaxy_mf{tag}_sim{i+1}_z{z}", save, show)

    # Colour scale used at each redshift
    if shared_scale:
        for z in sorted(z_limits, reverse=True):
            print(f"z = {z}: colour scale [{z_limits[z][0]:.3f}, {z_limits[z][1]:.3f}]")

    return z_limits

def plot_largest_galaxy_3panel(sid_list, path_list=PATH_LIST, rng_gas=[[-100, 100], [-100, 100]],
                               rng_star=[[-250, 250], [-250, 250]], save=False, show=True):
    # Magnetic field, stars on the same range, and stars on a wider range, with an info box
    for i, z, n, subhalo_id in largest_galaxies(sid_list, path_list):
        try:
            gas, stars, info = load_galaxy(path_list[i], n, subhalo_id)
            mf_data          = np.linalg.norm(gas['MagneticField'], axis=1)

        except (KeyError, FileNotFoundError) as e:
            print(f"Warning: {e} error has occured for sim {i+1}, snap_{n:03d}")
            continue

        # Histograms (stars weighted by mass)
        h_gas, _, _       = np.histogram2d(gas['Coordinates'][:, 0], gas['Coordinates'][:, 1], weights=mf_data, bins=150, range=rng_gas)
        h_star, _, _      = np.histogram2d(stars['Coordinates'][:, 0], stars['Coordinates'][:, 1], weights=stars['Masses'] * 1e10, bins=150, range=rng_gas)
        h_star_wide, _, _ = np.histogram2d(stars['Coordinates'][:, 0], stars['Coordinates'][:, 1], weights=stars['Masses'] * 1e10, bins=100, range=rng_star)

        # Plotting
        fig, ax = plt.subplots(1, 3, figsize=(24,8), dpi=60)

        im0 = ax[0].imshow(np.log10(h_gas.T + 1), origin="lower", cmap="viridis", extent=np.ravel(rng_gas))
        im1 = ax[1].imshow(np.log10(h_star.T + 1), origin="lower", cmap="viridis", extent=np.ravel(rng_gas))
        im2 = ax[2].imshow(np.log10(h_star_wide.T + 1), origin="lower", cmap="viridis", extent=np.ravel(rng_star))

        fig.colorbar(im0, ax=ax[0])
        fig.colorbar(im1, ax=ax[1])
        fig.colorbar(im2, ax=ax[2])

        ax[0].set_title(f"Magnetic field magnitude for largest galaxy for Simulation {i+1}, redshift {z}")
        ax[1].set_title(f"Stellar mass for largest galaxy for Simulation {i+1}, redshift {z}")
        ax[2].set_title(f"Stellar mass for largest galaxy for Simulation {i+1}, redshift {z} (wide view)")

        # Info box
        info_text = (f"$M_{{halo}}$ = {info['halo_mass']:.2e} $M_\\odot$\n"
                     f"$M_*$ = {info['stellar_mass']:.2e} $M_\\odot$\n"
                     f"$M_{{gas}}$ = {info['gas_mass']:.2e} $M_\\odot$\n"
                     f"COM = ({info['centre'][0]:.0f}, {info['centre'][1]:.0f})")

        ax[0].text(0.02, 0.98, info_text, transform=ax[0].transAxes,
                   va='top', ha='left', color='white', fontsize=12,
                   bbox=dict(facecolor='grey', alpha=0.5))

        for a in ax:
            a.set_axis_off()

        plt.tight_layout()
        finish_fig(fig, f"largest_galaxy_3panel_sim{i+1}_z{z}", save, show)

def galaxy_sizes(sid_list, path_list=PATH_LIST):
    # 95th percentile radius of the largest galaxy, in the x-y plane (z is the axis we project along)
    size_list = []

    for i, z, n, subhalo_id in largest_galaxies(sid_list, path_list):
        try:
            gas, stars, _ = load_galaxy(path_list[i], n, subhalo_id)

        except (KeyError, FileNotFoundError) as e:
            print(f"Warning: {e} error has occured for sim {i+1}, snap_{n:03d}")
            continue

        d_gas  = np.linalg.norm(gas['Coordinates'][:, :2], axis=1)
        d_star = np.linalg.norm(stars['Coordinates'][:, :2], axis=1)

        size_list.append((i, z, np.percentile(d_gas, 95), np.percentile(d_star, 95)))

    # Table of sizes
    print(f"{'Sim':>3}  {'z':>3}  {'r95 gas':>9}  {'r95 stars':>9}")
    for i, z, r_gas, r_star in sorted(size_list, key=lambda e: (-e[1], e[0])):
        print(f"{i+1:>3}  {z:>3}  {r_gas:9.1f}  {r_star:9.1f}")

    # Largest size overall, useful for choosing rng_gas / rng_star
    if size_list:
        max_gas  = max(e[2] for e in size_list)
        max_star = max(e[3] for e in size_list)
        print(f"\nMax r95 for gas:   {max_gas:.1f} ckpc/h")
        print(f"Max r95 for stars: {max_star:.1f} ckpc/h")

    return size_list

# ------------------------------------------------------------------------
# Spherically averaged profiles

def plot_profiles(path_list=PATH_LIST, mass_min=MAX_HALO_MASS/100, save=False, show=True):
    # Gas density, stellar density and magnetic field profiles, stacked over every halo above mass_min
    # Defining bins (same for all)
    res_min, res_max = 1, 366
    bins             = np.logspace(np.log10(res_min), np.log10(res_max), 21)
    shell_vol        = (4/3)*np.pi*(bins[1:]**3 - bins[:-1]**3)
    centres          = (bins[:-1] * bins[1:])**0.5          # geometric average cuz log bins

    accumulated = defaultdict((lambda: {'rad_gas':[], 'm_gas':[], 'rad_star':[], 'm_star':[], 'rad_B':[], 'mag_B':[], 'cell_vol': []}))  # indexed by (sim, z)

    # Main loop
    for simNum, path in enumerate(path_list):
        Nfiles, z_list = snap_info(path)

        for n in range(Nfiles):
            if z_list[n] is None:
                continue

            z = round(z_list[n])

            try:
                # Primary datasets
                group_data = il.groupcat.loadHalos(path, n, fields=['Group_M_Crit200', 'Group_R_Crit200', 'GroupPos'])

            except (FileNotFoundError, KeyError) as e:
                print(f"Warning: {e} error has occured for snap_{n:03d}")
                continue

            # Ignore groups with nothing
            if group_data['count'] == 0:
                continue

            valid = np.where(group_data['Group_M_Crit200'] > mass_min)[0]   # Selecting halos above mass threshold

            for group in valid:
                centre = group_data['GroupPos'][group]

                # Gas data
                gas_data = il.snapshot.loadHalo(path, n, group, 0, fields=['Coordinates', 'Masses', 'MagneticField', 'Density'])

                if 'Coordinates' in gas_data:
                    # Centre on halo
                    coords_centered = shift_centre(gas_data['Coordinates'], centre)
                    radii_gas       = np.linalg.norm(coords_centered, axis=1)
                    cell_vol        = gas_data['Masses'] / gas_data['Density']

                    accumulated[(simNum, z)]['rad_gas'].append(radii_gas)
                    accumulated[(simNum, z)]['m_gas'].append(gas_data['Masses'] * 1e10)
                    accumulated[(simNum, z)]['rad_B'].append(radii_gas)
                    accumulated[(simNum, z)]['mag_B'].append((np.linalg.norm(gas_data['MagneticField'], axis=1)))
                    accumulated[(simNum, z)]['cell_vol'].append(cell_vol)

                # Stellar data
                star_data = il.snapshot.loadHalo(path, n, group, 4, fields=['Coordinates', 'Masses'])

                if 'Coordinates' in star_data:
                    # Centre on halo
                    coords_centered = shift_centre(star_data['Coordinates'], centre)
                    radii_star      = np.linalg.norm(coords_centered, axis=1)

                    accumulated[(simNum, z)]['rad_star'].append(radii_star)
                    accumulated[(simNum, z)]['m_star'].append(star_data['Masses'] * 1e10)

    # Plotting
    all_z = sorted(set(z for (_, z) in accumulated), reverse=True)  # every redshift of every sim

    for z in all_z:
        fig, ax = plt.subplots(1, 3, figsize=(24,6))

        for sim in range(len(path_list)):

            if (sim, z) not in accumulated or not accumulated[(sim, z)]['rad_gas']:
                continue

            d = accumulated[(sim, z)]

            # Gas density
            rad_gas         = np.concatenate(d['rad_gas'])
            m_gas           = np.concatenate(d['m_gas'])
            m_gas_sum, _, _ = binned_statistic(rad_gas, m_gas, 'sum', bins=bins)
            rho_gas         = m_gas_sum/shell_vol

            # Stellar density (some halos have no stars)
            if d['rad_star']:
                rad_star         = np.concatenate(d['rad_star'])
                m_star           = np.concatenate(d['m_star'])
                m_star_sum, _, _ = binned_statistic(rad_star, m_star, 'sum', bins=bins)
                rho_star         = m_star_sum/shell_vol
                ax[1].loglog(centres, rho_star, label=f'Sim {sim+1}')

            # Magnetic field (volume weighted)
            cell_vol       = np.concatenate(d['cell_vol'])
            rad_mf         = np.concatenate(d['rad_B'])
            mag_mf         = np.concatenate(d['mag_B'])
            mag_sum, _, _  = binned_statistic(rad_mf, cell_vol * mag_mf, 'sum', bins=bins)
            avg_mf         = mag_sum/shell_vol

            ax[0].loglog(centres, rho_gas, label=f'Sim {sim+1}')
            ax[2].loglog(centres, avg_mf, label=f'Sim {sim+1}')

        for a, t in zip(ax, ['Gas density', 'Stellar density', 'Magnetic field']):
            a.set_xlabel('r [ckpc/h]'); a.set_title(f'{t}, z={z}'); a.legend()

        finish_fig(fig, f"profiles_z{z}", save, show)

    return accumulated

# ------------------------------------------------------------------------
# Command line

def run_all(save=True, show=False):
    # Every analysis in notebook order
    show_redshifts()
    plot_medians(save=save, show=show)
    plot_fstar_medians(save=save, show=show)
    plot_dm_gas(save=save, show=show)
    plot_mf_box(save=save, show=show)

    sid_list = find_largest_galaxies()
    plot_largest_galaxy_mf(sid_list, shared_scale=False, save=save, show=show)
    plot_largest_galaxy_mf(sid_list, shared_scale=True, save=save, show=show)
    plot_largest_galaxy_3panel(sid_list, save=save, show=show)
    galaxy_sizes(sid_list)

    plot_profiles(save=save, show=show)

if __name__ == "__main__":
    import argparse
    import matplotlib

    TASKS = ['redshifts', 'medians', 'fstar', 'dm', 'mf_box', 'galaxy_mf', 'galaxy_3panel', 'sizes', 'profiles', 'all']

    parser = argparse.ArgumentParser(description="Run the BSF simulation analyses and save the figures.")
    parser.add_argument('tasks', nargs='+', choices=TASKS, help="which analyses to run")
    parser.add_argument('--show', action='store_true', help="open each figure in a window instead of only saving it")
    parser.add_argument('--no-save', action='store_true', help="don't write figures to disk")
    parser.add_argument('--fig-dir', default=str(FIG_DIR), help="folder to save figures in (default: figures)")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")   # no windows, works on cluster nodes without a display

    FIG_DIR = Path(args.fig_dir)
    save    = not args.no_save
    show    = args.show

    if 'all' in args.tasks:
        run_all(save=save, show=show)

    else:
        sid_list = None

        for task in args.tasks:
            if task == 'redshifts':
                show_redshifts()

            elif task == 'medians':
                plot_medians(save=save, show=show)

            elif task == 'fstar':
                plot_fstar_medians(save=save, show=show)

            elif task == 'dm':
                plot_dm_gas(save=save, show=show)

            elif task == 'mf_box':
                plot_mf_box(save=save, show=show)

            elif task == 'profiles':
                plot_profiles(save=save, show=show)

            else:
                # Galaxy tasks share one search for the largest galaxies
                if sid_list is None:
                    sid_list = find_largest_galaxies()

                if task == 'galaxy_mf':
                    plot_largest_galaxy_mf(sid_list, save=save, show=show)

                elif task == 'galaxy_3panel':
                    plot_largest_galaxy_3panel(sid_list, save=save, show=show)

                elif task == 'sizes':
                    galaxy_sizes(sid_list)
