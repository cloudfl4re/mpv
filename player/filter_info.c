#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include <libavfilter/avfilter.h>
#include <libavutil/avutil.h>
#include <libavutil/opt.h>

#include <mpv/client.h>

#include "common/common.h"
#include "filters/f_lavfi.h"
#include "filters/user_filters.h"
#include "misc/json.h"
#include "misc/node.h"
#include "mpv_talloc.h"

static bool is_empty(const char *value)
{
    return !value || !value[0];
}

static bool wants_type(const char *requested, const char *type)
{
    return is_empty(requested) || strcmp(requested, "all") == 0 ||
           strcmp(requested, type) == 0;
}

static bool wants_lavfi_graph(const char *requested)
{
    return is_empty(requested) || strcmp(requested, "all") == 0 ||
           strcmp(requested, "lavfi") == 0 || strcmp(requested, "graph") == 0;
}

static bool has_lavfi_prefix(const char *name)
{
    return name && strncmp(name, "lavfi-", 6) == 0;
}

static bool builtin_filter_exists(const struct m_obj_list *list, const char *name)
{
    if (!name)
        return false;

    for (int n = 0; ; n++) {
        struct m_obj_desc desc = {0};
        if (!list->get_desc(&desc, n))
            return false;
        if (desc.name && strcmp(desc.name, name) == 0)
            return true;
    }
}

static const char *lavfi_syntax_name(void *ta_parent,
                                     const struct m_obj_list *builtin_list,
                                     const char *filter_name)
{
    if (builtin_filter_exists(builtin_list, filter_name))
        return talloc_asprintf(ta_parent, "lavfi-%s", filter_name);
    return filter_name;
}

static bool name_matches(const char *requested, const char *name)
{
    return is_empty(requested) || strcmp(requested, name) == 0;
}

static const char *media_type_name(enum AVMediaType type)
{
    switch (type) {
    case AVMEDIA_TYPE_VIDEO: return "video";
    case AVMEDIA_TYPE_AUDIO: return "audio";
    default: {
        const char *name = av_get_media_type_string(type);
        return name ? name : "unknown";
    }
    }
}

static const char *avopt_type_name(enum AVOptionType type)
{
    switch (type) {
    case AV_OPT_TYPE_FLAGS:             return "flags";
    case AV_OPT_TYPE_INT:               return "int";
    case AV_OPT_TYPE_INT64:             return "int64";
    case AV_OPT_TYPE_DOUBLE:            return "double";
    case AV_OPT_TYPE_FLOAT:             return "float";
    case AV_OPT_TYPE_STRING:            return "string";
    case AV_OPT_TYPE_RATIONAL:          return "rational";
    case AV_OPT_TYPE_BINARY:            return "binary";
    case AV_OPT_TYPE_DICT:              return "dict";
    case AV_OPT_TYPE_UINT64:            return "uint64";
    case AV_OPT_TYPE_IMAGE_SIZE:        return "imagesize";
    case AV_OPT_TYPE_PIXEL_FMT:         return "pixfmt";
    case AV_OPT_TYPE_SAMPLE_FMT:        return "samplefmt";
    case AV_OPT_TYPE_VIDEO_RATE:        return "fps";
    case AV_OPT_TYPE_DURATION:          return "duration";
    case AV_OPT_TYPE_COLOR:             return "color";
    case AV_OPT_TYPE_CHLAYOUT:          return "ch_layout";
    case AV_OPT_TYPE_BOOL:              return "bool";
    case AV_OPT_TYPE_CONST:
    default:
        return NULL;
    }
}

static bool avopt_is_numeric(enum AVOptionType type)
{
    switch (type) {
    case AV_OPT_TYPE_FLAGS:
    case AV_OPT_TYPE_INT:
    case AV_OPT_TYPE_INT64:
    case AV_OPT_TYPE_DOUBLE:
    case AV_OPT_TYPE_FLOAT:
    case AV_OPT_TYPE_UINT64:
    case AV_OPT_TYPE_DURATION:
    case AV_OPT_TYPE_BOOL:
        return true;
    default:
        return false;
    }
}

static void add_mpv_choices(struct mpv_node *dst,
                            const struct m_opt_choice_alternatives *choices)
{
    if (!choices)
        return;

    struct mpv_node *array = node_map_add(dst, "choices", MPV_FORMAT_NODE_ARRAY);
    for (int n = 0; choices[n].name; n++) {
        struct mpv_node *choice = node_array_add(array, MPV_FORMAT_NODE_MAP);
        node_map_add_string(choice, "name", choices[n].name);
        node_map_add_int64(choice, "value", choices[n].value);
    }
}

static const void *mpv_option_default(const struct m_obj_desc *desc,
                                      const struct m_option *opt)
{
    if (opt->defval)
        return opt->defval;
    if (desc->priv_defaults && opt->offset >= 0 && opt->type->size > 0)
        return (char *)desc->priv_defaults + opt->offset;
    return NULL;
}

static void add_mpv_option(struct mpv_node *options,
                           const struct m_obj_desc *desc,
                           const struct m_option *opt)
{
    if (!opt->name || !opt->type)
        return;

    struct mpv_node *entry = node_array_add(options, MPV_FORMAT_NODE_MAP);
    node_map_add_string(entry, "name", opt->name);
    node_map_add_string(entry, "type", opt->type->name);
    node_map_add_flag(entry, "expects-file", !!(opt->flags & M_OPT_FILE));
    node_map_add_flag(entry, "optional", !!(opt->flags & M_OPT_OPTIONAL_PARAM));

    if (opt->type->flags & M_OPT_TYPE_OPTIONAL_PARAM)
        node_map_add_flag(entry, "optional-param", true);

    bool has_range = opt->min < opt->max &&
        (opt->type->flags & M_OPT_TYPE_USES_RANGE);
    if (has_range && isfinite(opt->min))
        node_map_add_double(entry, "min", opt->min);
    if (has_range && isfinite(opt->max))
        node_map_add_double(entry, "max", opt->max);

    if (opt->type == &m_option_type_choice ||
        opt->type == &m_option_type_flags)
        add_mpv_choices(entry, opt->priv);

    const void *def_ptr = mpv_option_default(desc, opt);
    if (def_ptr) {
        struct mpv_node *def = node_map_add(entry, "default-value",
                                            MPV_FORMAT_NONE);
        if (m_option_get_node(opt, entry->u.list, def, (void *)def_ptr) < 0)
            def->format = MPV_FORMAT_NONE;
    }
}

static void add_mpv_filter(struct mpv_node *entry, const char *type,
                           const struct m_obj_desc *desc)
{
    node_map_add_string(entry, "name", desc->name);
    node_map_add_string(entry, "type", type);
    node_map_add_string(entry, "source", "mpv");
    if (desc->description)
        node_map_add_string(entry, "description", desc->description);
    node_map_add_flag(entry, "hidden", desc->hidden);

    struct mpv_node *options = node_map_add(entry, "options",
                                            MPV_FORMAT_NODE_ARRAY);
    for (const struct m_option *opt = desc->options; opt && opt->name; opt++)
        add_mpv_option(options, desc, opt);
}

static void add_lavfi_default(struct mpv_node *entry, const AVOption *opt)
{
    struct mpv_node *def = NULL;

    switch (opt->type) {
    case AV_OPT_TYPE_BOOL:
        node_map_add_flag(entry, "default-value", opt->default_val.i64 != 0);
        break;
    case AV_OPT_TYPE_FLAGS:
    case AV_OPT_TYPE_INT:
    case AV_OPT_TYPE_INT64:
    case AV_OPT_TYPE_UINT64:
    case AV_OPT_TYPE_DURATION:
        node_map_add_int64(entry, "default-value", opt->default_val.i64);
        break;
    case AV_OPT_TYPE_DOUBLE:
    case AV_OPT_TYPE_FLOAT:
        node_map_add_double(entry, "default-value", opt->default_val.dbl);
        break;
    case AV_OPT_TYPE_STRING:
    case AV_OPT_TYPE_IMAGE_SIZE:
    case AV_OPT_TYPE_COLOR:
    case AV_OPT_TYPE_VIDEO_RATE:
    case AV_OPT_TYPE_CHLAYOUT:
        if (opt->default_val.str)
            node_map_add_string(entry, "default-value", opt->default_val.str);
        break;
    case AV_OPT_TYPE_RATIONAL:
        def = node_map_add(entry, "default-value", MPV_FORMAT_NODE_MAP);
        node_map_add_int64(def, "num", opt->default_val.q.num);
        node_map_add_int64(def, "den", opt->default_val.q.den);
        break;
    default:
        break;
    }
}

static void add_lavfi_options(struct mpv_node *options, const AVFilter *filter)
{
    const AVClass *class = filter->priv_class;
    if (!class)
        return;

    const AVClass **class_ptr = &class;
    int offset = -1;
    for (const AVOption *opt = av_opt_next(class_ptr, NULL); opt;
         opt = av_opt_next(class_ptr, opt))
    {
        if (opt->type == AV_OPT_TYPE_CONST || opt->offset == offset)
            continue;
        offset = opt->offset;

        const char *type = avopt_type_name(opt->type);
        struct mpv_node *entry = node_array_add(options, MPV_FORMAT_NODE_MAP);
        node_map_add_string(entry, "name", opt->name);
        node_map_add_string(entry, "type", type ? type : "unknown");
        if (opt->help)
            node_map_add_string(entry, "help", opt->help);
        if (opt->unit)
            node_map_add_string(entry, "unit", opt->unit);
        if (avopt_is_numeric(opt->type) && isfinite(opt->min))
            node_map_add_double(entry, "min", opt->min);
        if (avopt_is_numeric(opt->type) && isfinite(opt->max))
            node_map_add_double(entry, "max", opt->max);
        add_lavfi_default(entry, opt);

        struct mpv_node *choices = NULL;
        const AVOption *sub = opt;
        while (1) {
            sub = av_opt_next(class_ptr, sub);
            if (!sub || sub->type != AV_OPT_TYPE_CONST)
                break;
            if (!choices)
                choices = node_map_add(entry, "choices",
                                       MPV_FORMAT_NODE_ARRAY);
            struct mpv_node *choice = node_array_add(choices,
                                                     MPV_FORMAT_NODE_MAP);
            node_map_add_string(choice, "name", sub->name);
            if (sub->help)
                node_map_add_string(choice, "help", sub->help);
            node_map_add_int64(choice, "value", sub->default_val.i64);
        }
    }
}

static void add_lavfi_pads(struct mpv_node *entry, const AVFilter *filter,
                           bool outputs)
{
    const AVFilterPad *pads = outputs ? filter->outputs : filter->inputs;
    int count = avfilter_filter_pad_count(filter, outputs);
    struct mpv_node *array = node_map_add(entry, outputs ? "outputs" : "inputs",
                                          MPV_FORMAT_NODE_ARRAY);

    for (int n = 0; n < count; n++) {
        struct mpv_node *pad = node_array_add(array, MPV_FORMAT_NODE_MAP);
        const char *name = avfilter_pad_get_name(pads, n);
        node_map_add_string(pad, "name", name ? name : "");
        node_map_add_string(pad, "type",
                            media_type_name(avfilter_pad_get_type(pads, n)));
    }
}

static bool add_lavfi_filter(struct mpv_node *entry, const char *type,
                             const char *syntax_name,
                             const char *filter_name)
{
    const AVFilter *filter = avfilter_get_by_name(filter_name);
    if (!filter)
        return false;

    node_map_add_string(entry, "name", syntax_name);
    if (strcmp(syntax_name, filter_name) != 0)
        node_map_add_string(entry, "filter-name", filter_name);
    node_map_add_string(entry, "type", type);
    node_map_add_string(entry, "source", "lavfi");
    if (filter->description)
        node_map_add_string(entry, "description", filter->description);
    node_map_add_flag(entry, "dynamic-inputs",
                      !!(filter->flags & AVFILTER_FLAG_DYNAMIC_INPUTS));
    node_map_add_flag(entry, "dynamic-outputs",
                      !!(filter->flags & AVFILTER_FLAG_DYNAMIC_OUTPUTS));
    add_lavfi_pads(entry, filter, false);
    add_lavfi_pads(entry, filter, true);

    struct mpv_node *options = node_map_add(entry, "options",
                                            MPV_FORMAT_NODE_ARRAY);
    add_lavfi_options(options, filter);
    return true;
}

static bool lavfi_requested_name_matches(const char *requested,
                                         const char *syntax_name,
                                         const char *filter_name)
{
    if (is_empty(requested))
        return true;
    if (has_lavfi_prefix(requested))
        return strcmp(requested + 6, filter_name) == 0;
    if (strcmp(requested, syntax_name) == 0)
        return true;
    return !has_lavfi_prefix(syntax_name) && strcmp(requested, filter_name) == 0;
}

static void add_filter_info_list(struct mpv_node *array, const char *type,
                                 const struct m_obj_list *builtin_list,
                                 const char *requested_name)
{
    if (!has_lavfi_prefix(requested_name)) {
        for (int n = 0; ; n++) {
            struct m_obj_desc desc = {0};
            if (!builtin_list->get_desc(&desc, n))
                break;
            if (!desc.name || !name_matches(requested_name, desc.name))
                continue;
            add_mpv_filter(node_array_add(array, MPV_FORMAT_NODE_MAP), type,
                           &desc);
        }
    }

    void *tmp = talloc_new(NULL);
    const char **lavfi_filters = builtin_list->get_lavfi_filters
        ? builtin_list->get_lavfi_filters(tmp)
        : NULL;

    for (int n = 0; lavfi_filters && lavfi_filters[n]; n++) {
        const char *filter_name = lavfi_filters[n];
        const char *syntax_name = lavfi_syntax_name(tmp, builtin_list,
                                                    filter_name);
        if (!lavfi_requested_name_matches(requested_name, syntax_name,
                                          filter_name))
            continue;
        struct mpv_node *entry = node_array_add(array, MPV_FORMAT_NODE_MAP);
        if (!add_lavfi_filter(entry, type, syntax_name, filter_name))
            array->u.list->num--;
    }

    talloc_free(tmp);
}

static bool lavfi_graph_name_matches(const char *requested,
                                     const char *filter_name)
{
    if (is_empty(requested))
        return true;
    if (has_lavfi_prefix(requested))
        requested += 6;
    return strcmp(requested, filter_name) == 0;
}

static void add_lavfi_graph_filter(struct mpv_node *entry,
                                   const AVFilter *filter)
{
    node_map_add_string(entry, "name", filter->name);
    node_map_add_string(entry, "type", "lavfi");
    node_map_add_string(entry, "source", "lavfi");
    if (filter->description)
        node_map_add_string(entry, "description", filter->description);
    node_map_add_flag(entry, "dynamic-inputs",
                      !!(filter->flags & AVFILTER_FLAG_DYNAMIC_INPUTS));
    node_map_add_flag(entry, "dynamic-outputs",
                      !!(filter->flags & AVFILTER_FLAG_DYNAMIC_OUTPUTS));
    add_lavfi_pads(entry, filter, false);
    add_lavfi_pads(entry, filter, true);

    struct mpv_node *options = node_map_add(entry, "options",
                                            MPV_FORMAT_NODE_ARRAY);
    add_lavfi_options(options, filter);
}

static void add_lavfi_graph_info_list(struct mpv_node *array,
                                      const char *requested_name)
{
    void *opaque = NULL;
    const AVFilter *filter = NULL;
    while ((filter = av_filter_iterate(&opaque))) {
        if (!filter->name || !lavfi_graph_name_matches(requested_name,
                                                       filter->name))
            continue;
        add_lavfi_graph_filter(node_array_add(array, MPV_FORMAT_NODE_MAP),
                               filter);
    }
}

char *mpv_filter_info_json(const char *type, const char *name)
{
    if (!is_empty(type) && strcmp(type, "all") != 0 &&
        strcmp(type, "vf") != 0 && strcmp(type, "af") != 0 &&
        strcmp(type, "lavfi") != 0 && strcmp(type, "graph") != 0)
        return NULL;

    struct mpv_node root;
    node_init(&root, MPV_FORMAT_NODE_MAP, NULL);

    if (wants_type(type, "vf")) {
        add_filter_info_list(node_map_add(&root, "vf", MPV_FORMAT_NODE_ARRAY),
                             "vf", &vf_obj_list, name);
    }
    if (wants_type(type, "af")) {
        add_filter_info_list(node_map_add(&root, "af", MPV_FORMAT_NODE_ARRAY),
                             "af", &af_obj_list, name);
    }
    if (wants_lavfi_graph(type)) {
        add_lavfi_graph_info_list(node_map_add(&root, "lavfi",
                                               MPV_FORMAT_NODE_ARRAY),
                                  name);
    }

    char *json = talloc_strdup(NULL, "");
    if (!json || json_write(&json, &root) < 0) {
        mpv_free_node_contents(&root);
        talloc_free(json);
        return NULL;
    }

    mpv_free_node_contents(&root);
    return json;
}
