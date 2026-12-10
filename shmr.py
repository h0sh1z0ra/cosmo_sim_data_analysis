def print_redshifts(path:str, Nsnaps) -> list:
    import glob, h5py

    # files = sorted(glob.glob(f"{path}/snapdir_*/snap_*.0.hdf5"))
    z_list = []

    for n in range(Nsnaps):
        matches = glob.glob(f"{path}/snapdir_{n:03d}/snap_*.0.hdf5")
        if not matches:
            z_list.append(None)
            continue

        with h5py.File(matches[0], "r") as snapfile:
            z = snapfile['Header'].attrs['Redshift']
            z_list.append(z)
    return z_list

# def hmf(path):

def shmr(path:str):
    import glob
    import numpy as np
    import illustris_python as il
    import matplotlib.pyplot as plt

    # Constants
    files = glob.glob(f"{path}/snapdir_*")
    Nfiles = len(files)
    z_list = print_redshifts(path, Nfiles)

# Add median, add redshift comparison, HaloMass,

    # Loop through all snaps
    for n in range(Nfiles):
        try:
            subhalo_data = il.groupcat.loadSubhalos(path, n, fields=
                                                ['SubhaloPos', 'SubhaloMassInRadType', 'SubhaloHalfmassRadType', 'SubhaloMass'])
                                                # HaloMass

        except FileNotFoundError:
            print(f"WARNING: File missing for snap {n:03d}")
            continue 

        # Skips plotting snaps with count 0
        if subhalo_data['count'] == 0:
                continue
        
        # Defining halo and stellar masses
        halo_masses = subhalo_data['SubhaloMass'].sum(axis=1) * 1e10
        stellar_masses = subhalo_data['SubhaloMassInRadType'][:,4] * 1e10

        # Resolved halos only
        resolved = halo_masses > 1e9
        ratio = stellar_masses[resolved] / halo_masses[resolved]

        # Plotting
        fig, ax = plt.subplots(figsize=(8,6))

        ax.scatter(np.log10(halo_masses[resolved]), ratio, s=1, alpha=0.5)
        ax.plot(np.log10(halo_masses[resolved]), ratio, s=1, alpha=0.5)
        ax.set_xlabel(r'$\log_{10}(\mathrm{Halo\ Mass\ [M_\odot/h]})$')
        ax.set_ylabel(r'$\log_{10}(\mathrm{Stellar\ Mass} / \mathrm{Halo\ Mass})$')
        ax.set_title(f'Stellar-to-Halo Mass Relation, Redshift: {z_list[n]:.1f}')

        ax.set_ylim([0, 0.5])
        fig.show()
    