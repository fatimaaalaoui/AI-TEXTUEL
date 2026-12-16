"""Faux Context7 : resolve-library-id(libraryName, query) puis query-docs(libraryId, query)."""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("fake-context7")


@mcp.tool(name="resolve-library-id")
def resolve(libraryName: str, query: str) -> str:
    if libraryName == "inconnue":
        return "No libraries found."
    return f"Available Libraries:\n- Title: {libraryName}\n- Context7-compatible library ID: /dmlc/xgboost\n- Description: ..."


@mcp.tool(name="query-docs")
def query_docs(libraryId: str, query: str) -> str:
    return (f"Documentation de {libraryId} pour « {query} » : utiliser xgb.XGBClassifier(n_estimators=200, max_depth=6, "
            "learning_rate=0.1) puis appeler fit(X_train, y_train) et predict(X_test). Le paramètre n_estimators fixe le nombre "
            "d'arbres, max_depth limite la profondeur de chaque arbre et learning_rate contrôle la contribution de chaque arbre. "
            "Utiliser early_stopping_rounds avec un jeu de validation pour éviter le surapprentissage de XGBoost.")


if __name__ == "__main__":
    mcp.run()
