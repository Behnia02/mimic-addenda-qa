"""Demo settings shared by the screens and the tests (one place to change them)."""

# Reviewers shown in the demo (QA manager assignment, reviewer sidebar, workload).
# Sorted alphabetically by name, ignoring the title "Dr.", whatever order they are written in.
REVIEWERS = sorted(["Dr. Afonso Joao", "Dr. Behnia Ghadiani", "Dr. Catarina Palma"],
                   key=lambda name: name.split(" ", 1)[-1])
