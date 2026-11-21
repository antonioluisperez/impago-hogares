"""Ejecuta el proyecto completo de principio a fin."""
import business
import download
import explain
import features
import models
import visualize

if __name__ == "__main__":
    for step in (download, features, models, business, explain, visualize):
        print(f"== {step.__name__}")
        step.main()
