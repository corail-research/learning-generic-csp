import ast
from itertools import product
import numpy as np
from typing import Dict, List
import xml
import xml.etree.ElementTree as ET


class Variable:
    """
    Attributes:
    - name (str): variable's name
    - domain (List[List[int]]): all intervals comprising the variable's domain; ex: [[1,5], [8], [11, 16]] means that the variable's domain is {1, 2, 3, 4, 5, 8, 11, 12, 13, 14, 15, 16}
    - type of the variable (str): int or real, 
    """
    def __init__(self, name: str, domain: List[List[int]], variable_type: str = "int"):
        self.name = name
        self.domain = domain
        self.variable_type = variable_type

    def __repr__(self):
        return repr(f"""Name: {self.name} Domain: {self.domain}""")

def array_index_range(selector, size, start_index):
    """Expand one dimension in declared coordinates, including both range endpoints."""
    stop = start_index + size
    if not selector:
        return range(start_index, stop)
    first, separator, last = selector.partition("..")
    lo = int(first)
    hi = int(last) if separator else lo
    if not start_index <= lo <= hi < stop:
        raise ValueError(f"Array index {selector!r} outside {start_index}..{stop - 1}")
    return range(lo, hi + 1)


def array_selectors(reference, rank):
    name, bracket, suffix = reference.partition("[")
    selectors = suffix[:-1].split("][")
    if not bracket or not suffix.endswith("]") or len(selectors) != rank:
        raise ValueError(f"Invalid rank or syntax in array reference {reference!r}")
    return name, selectors


class VariableArray:
    def __init__(self, size: List[int], variables: List[Variable], variable_type: str = "int", start_index=0):
        self.size = size
        self.variables = {var.name: var for var in variables}
        self.variable_type = variable_type
        self.start_index = start_index

    def get_all_variables_from_implicit_subarray_name(self, subarray_name):
        return self.get_all_variables_from_shortened_subarray_name(subarray_name)

    def get_all_variables_from_shortened_subarray_name(self, subarray_name):
        """Expand whole dimensions, ranges and individual coordinates in lexicographic order."""
        name, selectors = array_selectors(subarray_name, len(self.size))
        axes = [array_index_range(selector, size, self.start_index)
                for selector, size in zip(selectors, self.size)]
        return [name + "".join(f"[{i}]" for i in indices) for indices in product(*axes)]

class InstanceVariables:
    def __init__(self, integer_variables: Dict[str, Variable], array_variables: Dict[str, VariableArray], collect_domains=True):
        self.integer_variables = integer_variables
        self.array_variables = array_variables
        domain_union, variable_types = self.get_domain_and_types() if collect_domains else (None, None)
        self.domain_union = domain_union
        self.variable_types = variable_types
    
    def contains_variable(self, variable_name:str):
        if "[]" in variable_name or ".." in variable_name:
            array_name = variable_name[:variable_name.find("[")]
            return array_name in self.array_variables
        if variable_name in self.integer_variables:
            return True
        for _, array_vars in self.array_variables.items():
            for var_name, _ in array_vars.variables.items():
                if var_name == variable_name:
                    return True
        return False
    
    def get_domain_and_types(self):
        """Get the union of domain of all variables in the instance"""
        domain = set()
        variable_types = set()
        for _, var in self.integer_variables.items():
            domain.update(var.domain)
            variable_types.add(var.variable_type)
        for _, array_vars in self.array_variables.items():
            for _, var in array_vars.variables.items():
                domain.update(var.domain)
                variable_types.add(var.variable_type)
        return sorted(list(domain)), variable_types

def parse_all_variables(variables:List[xml.etree.ElementTree.Element], domain_parser=None):
    """Parses all variables in a given instance

    Args:
        variables (List[xml.etree.ElementTree.Element]): root of variables in given XCSP3 problem
    """
    array_vars = variables[0].findall("array")
    base_vars = variables[0].findall("var")
    parsed_integer_variables = parse_variables(base_vars, domain_parser or parse_variable_domain)
    parsed_array_variables = parse_array_variables(array_vars, domain_parser or parse_variable_domain)
    
    return InstanceVariables(parsed_integer_variables, parsed_array_variables, collect_domains=domain_parser is None)

def parse_array_variables(array_vars: List[xml.etree.ElementTree.Element], domain_parser=None) -> dict:
    """Parse all array variables and return the output as a dict where keys are the name of the arrays and values are of type List[Variable]
    Args:
        array_vars: list containing all array variables

    Returns:
        example: {
            "x": [Variable("x[0]", [1, 4]), Variable("x[1]", [1, 5])],
            "y": [Variable("y[0]", [4, 7]), Variable("y[1]", [1, 9])]
        }
    """
    instance_variables = {}
    domain_parser = domain_parser or parse_variable_domain
    for array in array_vars:
        other_domain = None
        domain = None
        array_variables = []
        array_name = array.attrib["id"]
        variable_type = array.attrib.get("type", "int")
        array_dimensions = get_array_dimensions(array.attrib["size"])
        start_index = int(array.get("startIndex", "0"))
        array_domains_parsed = np.zeros(array_dimensions)
        for variable in array:
            if variable.tag == "domain":
                domain = domain_parser(variable.text, variable_type)
                var_names = variable.attrib["for"].split()
                for new_var_name in var_names:
                    if new_var_name == "others":
                        other_domain = domain
                        continue
                    owner, current_array_dims = array_selectors(new_var_name, len(array_dimensions))
                    if owner != array_name:
                        raise ValueError(f"Domain override {new_var_name!r} does not belong to array {array_name!r}")
                    parse_variable(
                        array_name,
                        0,
                        current_array_dims,
                        [],
                        domain,
                        array_variables,
                        array_dimensions,
                        array_domains_parsed,
                        variable_type,
                        start_index
                    )
        if domain is None:
            domain = domain_parser(array.text, variable_type)

        for i, val in enumerate(array_domains_parsed.flatten()):
            if val == 0:
                real_index = [start_index + index for index in np.unravel_index(i, tuple(array_dimensions))]
                new_var = build_variable(array_name, real_index, other_domain if other_domain is not None else domain, variable_type)
                array_variables.append(new_var)
        new_array = VariableArray(array_dimensions, array_variables, variable_type, start_index)
        instance_variables[array_name] = new_array

    return instance_variables

def parse_variable(
    var_name:str, 
    dim_index:0, 
    dimensions:List[str],
    current_position:List[int],
    domain:List[List[int]],
    variables:List[Variable],
    sizes:List[int],
    allocated_variables:np.array,
    variable_type:str = "int",
    start_index: int = 0):
    """Recursively parse variables

    Args:
        var_name: name of array variable 
        dim_index : index of the current position in the array
        dimensions : dimension where the variable domains are defined
        current_position : suffix to append to the variable name
        domain : domain for the variable(s); defined as intervals
        variables : contains variables created
        sizes : dimensions of the variable array
        allocated_variables : np.array of binary values; keeps track of which values were allocated
        variable_type : type of the variable
    """
    if dim_index == len(dimensions):
        new_variable = build_variable(var_name, current_position, domain, variable_type)
        variables.append(new_variable)
        allocated_variables[tuple(i - start_index for i in current_position)] = 1
        return
    for dim in array_index_range(dimensions[dim_index], sizes[dim_index], start_index):
        current_position.append(dim)
        parse_variable(var_name, dim_index + 1, dimensions, current_position, domain, variables,
                       sizes, allocated_variables, variable_type, start_index)
        current_position.pop()

def build_variable(variable_name:str, current_position:List[int], domain:List[List[int]], variable_type:str = "int"):
    """Create a variable
    """
    position_as_name = "".join(f"[{i}]" for i in current_position)
    full_variable_name = variable_name + position_as_name
    new_var = Variable(full_variable_name, domain, variable_type)

    return new_var

def parse_variables(base_vars, domain_parser=None):
    instance_variables = {}
    domain_parser = domain_parser or parse_variable_domain
    for var in base_vars:
        variable_name = var.attrib["id"]
        variable_type = var.attrib.get("type", "int")
        base_var = var.attrib.get("as")
        if var.text is not None:
            domain = domain_parser(var.text, variable_type)
        elif base_var is not None:
            domain = instance_variables[base_var].domain
        else:
            raise("Unrecognized variable domain")
        new_var = build_variable(variable_name, "", domain, variable_type)
        instance_variables[variable_name] = new_var
    return instance_variables

def get_array_dimensions(size:str) -> int:
    """Compute array dimensions
    """
    dimension_sizes = ast.literal_eval(
        "[" + size.replace("]", ",").replace("[", "") + "]")
    return dimension_sizes

def parse_variable_domain(raw_domain:str, variable_type:str = "int"):
    """Get the domain 

    Args:
        raw_domain : domain expressed as string
        variable_type : type of the variable

    Returns:
        domain: List[Union[int, float]]
    """
    domain = []
    numeric = int if variable_type == "int" else float
    for token in raw_domain.replace("infinity", "inf").split():
        if ".." in token:
            start, end = map(numeric, token.split(".."))
            if variable_type == "int":
                domain.extend(range(start, end + 1))
            else:
                domain.extend([start, end])
        else:
            domain.append(numeric(token))
    return domain
        
def parse_arg_variables(arg: str, instance_variables: Dict) -> List[str]:
    """Parses the variables involved in an <args> section

    Args:
        arg (str): <arg> element in sum group or <list> in basic sum constraint
        instance_variables (Dict): variables involved in the problem

    Returns:
        List[str]: _description_
    """
    
    variables = []
    for array in arg.split():
        array_name, bracket, _ = array.partition("[")
        if ".." in array or "[]" in array:
            new_vars = instance_variables.array_variables[array_name].get_all_variables_from_shortened_subarray_name(array)
            variables.extend(new_vars)
        else:
            declared = instance_variables.array_variables.get(array_name) if bracket else None
            if declared is not None and array not in declared.variables:
                raise ValueError(f"Undeclared array coordinate {array!r}")
            variables.append(array)
    
    return variables

if __name__ == "__main__":
    import os
    directory = r"C:/Users/leobo/Desktop/École/Poly/SeaPearl/instancesXCSP22/MiniCOP"
    all_files = [os.path.join(directory, file) for file in os.listdir(directory)]
    directory = r"C:/Users/leobo/Desktop/École/Poly/SeaPearl/instancesXCSP22/MiniCSP"
    all_files += [os.path.join(directory, file) for file in os.listdir(directory)]
    # for file_path in all_files:
    file_path = r"C:\Users\leobo\Desktop\École\Poly\Recherche\Generic-Graph-Representation\Graph-Representation\src\models\decision_tsp\text.xml"
    root = ET.parse(file_path)
    variables = root.findall("variables")
    parsed_variables = parse_all_variables(variables)
    a = 1
        # a = 1
