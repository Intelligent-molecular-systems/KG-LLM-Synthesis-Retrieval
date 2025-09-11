#include <cypher-parser.h>
#include <stdio.h>
#include <stdbool.h>

/* ---- helper must come first or at least be prototyped ------------- */
static void jstr(const char *s, FILE *f)
{
    fputc('"', f);
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\')
            fputc('\\', f);
        fputc(*p, f);
    }
    fputc('"', f);
}

/* ---- global ------------------------------------------------------- */
bool contains_error_node = false;

/* ---- stripped-down save_ast --------------------------------------- */
void save_ast(const cypher_astnode_t *node, FILE *f, int indent)
{
    if (!node) { fputs("null", f); return; }

    if (cypher_astnode_type(node) == CYPHER_AST_ERROR)
        contains_error_node = true;

    for (int i = 0; i < indent; ++i) fputc(' ', f);

    fputs("{\"type\":", f);
    jstr(cypher_astnode_typestr(cypher_astnode_type(node)), f);

    cypher_astnode_type_t type = cypher_astnode_type(node);  /* <-- value, not pointer */

    if (type == CYPHER_AST_LABEL) {
        fputs(",\"label\":", f);
        jstr(cypher_ast_label_get_name(node), f);

    } else if (type == CYPHER_AST_RELTYPE) {
        fputs(",\"reltype\":", f);
        jstr(cypher_ast_reltype_get_name(node), f);

    } else if (type == CYPHER_AST_REL_PATTERN) {
        enum cypher_rel_direction d = cypher_ast_rel_pattern_get_direction(node);
        const char *dir =
            d == CYPHER_REL_INBOUND       ? "inbound" :
            d == CYPHER_REL_OUTBOUND      ? "outbound" :
            d == CYPHER_REL_BIDIRECTIONAL ? "bidirectional" : NULL;
        if (dir) { fputs(",\"direction\":", f); jstr(dir, f); }
    }

    /* recurse … (unchanged) */
    fputs(",\"children\":[", f);
    unsigned int n = cypher_astnode_nchildren(node);
    for (unsigned int i = 0; i < n; ++i) {
        save_ast(cypher_astnode_get_child(node, i), f, indent + 2);
        if (i + 1 < n) fputc(',', f);
    }
    fputs("]}", f);
}


int main(void)
{
    char   *query    = NULL;      /* will be allocated by open_memstream */
    size_t  query_sz = 0;
    FILE   *sink     = open_memstream(&query, &query_sz);
    if (!sink) { perror("open_memstream"); return EXIT_FAILURE; }

    /* copy stdin → in-memory stream */
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, stdin)) > 0)
        fwrite(buf, 1, n, sink);

    fclose(sink);                 /* flushes and finalises query/query_sz */
    if (!query || query_sz == 0)  /* empty input */
        return EXIT_FAILURE;

    /* ------------ parse ------------------------------------ */
    cypher_parse_result_t *result = cypher_parse(query, NULL, NULL, 0);
    if (!result) { perror("cypher_parse"); free(query); return EXIT_FAILURE; }

    /* ------------ serialise (filtered) AST ----------------- */
    unsigned int roots = cypher_parse_result_nroots(result);

    fputs("{\"script\":{\"type\":\"script\",\"children\":[\n", stdout);
    for (unsigned int i = 0; i < roots; ++i) {
        save_ast(cypher_parse_result_get_root(result, i), stdout, 2);
        if (i + 1 < roots) fputs(",\n", stdout);
    }
    fputs("]}}\n", stdout);   

    /* ------------ error-node check ------------------------- */
    if (contains_error_node) {
        fprintf(stderr, "AST contains an error node.\nQuery:\n%s\n", query);
        cypher_parse_result_free(result);
        free(query);
        return EXIT_FAILURE;
    }

    /* ------------ tidy up ---------------------------------- */
    cypher_parse_result_free(result);
    free(query);
    return EXIT_SUCCESS;
}


