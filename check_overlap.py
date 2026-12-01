from rdkit import Chem
from tdc.benchmark_group import admet_group


def canon(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def main():
    group = admet_group(path='data/')
    for name in ['Caco2_Wang']:
        bench = group.get(name)
        train = {canon(s) for s in bench['train_val']['Drug']} - {None}
        test = {canon(s) for s in bench['test']['Drug']} - {None}
        print(f"{name}: train {len(train)}, test {len(test)}, "
              f"overlap {len(train & test)}")


if __name__ == '__main__':
    main()