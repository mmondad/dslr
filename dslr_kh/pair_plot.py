import pandas as pd
import os
import seaborn as sns
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("datasets/dataset_train.csv")
    matieres = [
        "Arithmancy",
        "Astronomy",
        "Herbology",
        "Defense Against the Dark Arts",
        "Divination",
        "Muggle Studies",
        "Ancient Runes",
        "History of Magic",
        "Transfiguration",
        "Potions",
        "Care of Magical Creatures",
        "Charms",
        "Flying"
    ]
    palette = {
    "Gryffindor": "red",
    "Hufflepuff": "orange",
    "Ravenclaw": "blue",
    "Slytherin": "green"
}
    os.makedirs("pair_plots", exist_ok=True)
    print("Creating pair plots for all subjects...")
    sns.pairplot(df, vars=matieres, hue="Hogwarts House", palette=palette)
    plt.savefig("pair_plots/pair_plot.png")
    plt.show()

if __name__ == "__main__":
    main()